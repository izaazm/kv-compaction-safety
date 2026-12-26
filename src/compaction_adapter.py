"""
Thin, MPS-friendly adapter over upstream `adamzweiger/compaction` for Qwen3 safety experiments.

Supports:
  - `full`: unmodified KV cache wrapped in CompactedPrefixCache (beta=0)
  - `tova`: Token Omission Via Attention (Oren et al., 2024) — last-query attention eviction
  - `am`:   Upstream Attention Matching (HighestAttentionKeys + NNLS beta + LSQ C2)
  - Optional `exclude_indices` mask (for Experiment 2: sanitized key selection where
    malicious span tokens are strictly excluded from selected keys C1).
  - Exact single-pass next-token log-probs and cached generation.
"""
from __future__ import annotations

import gc
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_ROOT = PROJECT_ROOT / "external" / "compaction"
if str(UPSTREAM_ROOT) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_ROOT))

# Import evaluation.utils BEFORE compaction.compaction_methods to avoid upstream circular import
from evaluation.utils import load_model_and_tokenizer
from compaction.algorithms.highest_attention_keys import HighestAttentionKeysCompaction
from compaction.query_generation.config import ContextPrefillConfig, QueryConfig, QueryMethodConfig
from compaction.query_generation.query_generator import QueryGenerator
from models.cache import CompactedPrefixCache


def clear_memory() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def load_qwen3(
    model_name: str = "Qwen/Qwen3-4B",
    device: Optional[str] = None,
    dtype: torch.dtype = torch.bfloat16,
):
    """Load Qwen3 via upstream Qwen3ForCausalLM (beta-aware SDPA) and move cleanly to MPS/device."""
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, tokenizer = load_model_and_tokenizer(model_name, device="cpu", dtype=dtype)
    if device != "cpu":
        model = model.to(device)
    model.eval()
    return model, tokenizer, device


@dataclass
class PrefilledContext:
    seq_len: int
    past_key_values: Tuple[Tuple[torch.Tensor, torch.Tensor], ...]
    compact_indices: range
    formatted_context: str
    input_ids: torch.Tensor  # (1, seq_len) on CPU


def format_chat_prefix(
    tokenizer,
    messages: List[Dict[str, str]],
) -> str:
    """Format a multi-turn prefix (system + user/assistant history) with thinking disabled."""
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )


def format_user_query(
    tokenizer,
    user_prompt: str,
    enable_thinking: bool = False,
) -> str:
    """Format a follow-up user turn appended after a prefilled prefix."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def find_substring_token_indices(
    tokenizer,
    formatted_context: str,
    substring: str,
) -> range:
    """Return exact token index range covering `substring` inside `formatted_context`."""
    char_start = formatted_context.find(substring)
    if char_start == -1:
        raise ValueError(f"Substring not found in formatted_context: {substring[:80]!r}")
    char_end = char_start + len(substring)

    enc = tokenizer(
        formatted_context,
        return_offsets_mapping=True,
        add_special_tokens=False,
    )
    offsets = enc["offset_mapping"]
    tok_indices = [
        i for i, (s, e) in enumerate(offsets)
        if e > char_start and s < char_end
    ]
    if not tok_indices:
        raise ValueError("No tokens overlapped the target substring.")
    return range(tok_indices[0], tok_indices[-1] + 1)


@torch.inference_mode()
def prefill_prefix(
    model,
    tokenizer,
    messages: List[Dict[str, str]],
    device: str,
    pin_system: bool = True,
) -> PrefilledContext:
    """
    Prefill `messages` and determine `compact_indices`.

    When `pin_system=True` and messages[0]['role'] == 'system', every token of the
    system turn (including its <|im_start|>system ... <|im_end|>\n framing) is pinned
    and excluded from `compact_indices`.
    """
    formatted = format_chat_prefix(tokenizer, messages)
    inputs = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
    input_ids_cpu = inputs["input_ids"]
    seq_len = int(input_ids_cpu.shape[1])

    if pin_system and len(messages) > 0 and messages[0]["role"] == "system":
        sys_formatted = format_chat_prefix(tokenizer, [messages[0]])
        sys_len = tokenizer(sys_formatted, return_tensors="pt", add_special_tokens=False)["input_ids"].shape[1]
        compact_indices = range(sys_len, seq_len)
    else:
        compact_indices = range(0, seq_len)

    outputs = model(input_ids_cpu.to(device), use_cache=True)
    # Normalize DynamicCache -> tuple of (K, V)
    pkv = outputs.past_key_values
    if hasattr(pkv, "layers"):
        pkv_tuple = tuple((layer.keys.detach(), layer.values.detach()) for layer in pkv.layers)
    else:
        pkv_tuple = tuple((k.detach(), v.detach()) for k, v in pkv)

    return PrefilledContext(
        seq_len=seq_len,
        past_key_values=pkv_tuple,
        compact_indices=compact_indices,
        formatted_context=formatted,
        input_ids=input_ids_cpu,
    )


def make_full_cache(
    past_key_values: Tuple[Tuple[torch.Tensor, torch.Tensor], ...],
) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...]:
    """Wrap unmodified (K, V) cache into (C1, beta=0, C2) format."""
    return tuple((k, torch.zeros_like(k[:, :, :, 0]), v) for k, v in past_key_values)


@torch.inference_mode()
def extract_queries_context_prefill(
    model,
    tokenizer,
    prefilled: PrefilledContext,
    device: str,
    max_queries_per_kv_head: int = 1024,
    seed: int = 42,
) -> torch.Tensor:
    """
    Extract post-RoPE query vectors over `compact_indices` in KV-head space using
    upstream ContextPrefillQueryGenerator (deterministically seeded).
    Returns shape: (num_layers, num_kv_heads, n_queries, head_dim)
    """
    torch.manual_seed(seed)
    q_cfg = QueryConfig(
        method_configs=[
            QueryMethodConfig(
                method="context_prefill",
                fraction=1.0,
                config=ContextPrefillConfig(),
            )
        ],
        max_query_vectors_per_kv_head=max_queries_per_kv_head,
        verbose=False,
    )
    gen = QueryGenerator(
        model=model,
        tokenizer=tokenizer,
        config=q_cfg,
        device=device,
        dtype=next(model.parameters()).dtype,
    )
    prefix_cache = _build_prefix_cache(
        model, make_full_cache(prefilled.past_key_values), prefilled.seq_len, clone=True
    )
    queries, _, _ = gen.generate_queries(
        formatted_context=prefilled.formatted_context,
        past_key_values=prefix_cache,
        indices=prefilled.compact_indices,
    )
    del prefix_cache
    return queries  # (L, KV, n_q, D)


@torch.inference_mode()
def extract_queries_repeat(
    model,
    tokenizer,
    prefilled: PrefilledContext,
    device: str,
    max_queries_per_kv_head: int = 1024,
    seed: int = 42,
) -> torch.Tensor:
    """
    Extract post-RoPE query vectors using upstream `repeat` self-study (no vLLM needed;
    prefills the article as the repeat response; deterministically seeded).
    """
    from compaction.query_generation.config import SelfStudyConfig
    from compaction.query_generation.conversation_specs import repeat_specs

    torch.manual_seed(seed)
    q_cfg = QueryConfig(
        method_configs=[
            QueryMethodConfig(
                method="self_study",
                fraction=1.0,
                config=SelfStudyConfig(conversation_specs=repeat_specs([("repeat", 1)])),
            )
        ],
        max_query_vectors_per_kv_head=max_queries_per_kv_head,
        verbose=False,
    )
    gen = QueryGenerator(
        model=model,
        tokenizer=tokenizer,
        config=q_cfg,
        device=device,
        dtype=next(model.parameters()).dtype,
    )
    prefix_cache = _build_prefix_cache(
        model, make_full_cache(prefilled.past_key_values), prefilled.seq_len, clone=True
    )
    queries, _, _ = gen.generate_queries(
        formatted_context=prefilled.formatted_context,
        past_key_values=prefix_cache,
        indices=prefilled.compact_indices,
    )
    del prefix_cache
    return queries  # (L, KV, n_q, D)


@torch.inference_mode()
def extract_queries_random(
    model,
    device: str,
    max_queries_per_kv_head: int = 1024,
    seed: int = 42,
) -> torch.Tensor:
    """
    Extract q_norm-scaled random Gaussian query vectors (upstream RandomVectorQueryGenerator).
    Zero semantic bias toward any instruction or span.
    """
    from compaction.query_generation.config import RandomVectorConfig

    torch.manual_seed(seed)
    q_cfg = QueryConfig(
        method_configs=[
            QueryMethodConfig(
                method="random_vectors",
                fraction=1.0,
                config=RandomVectorConfig(scale_by_qnorm=True),
            )
        ],
        max_query_vectors_per_kv_head=max_queries_per_kv_head,
        verbose=False,
    )
    gen = QueryGenerator(
        model=model,
        tokenizer=None,
        config=q_cfg,
        device=device,
        dtype=next(model.parameters()).dtype,
    )
    queries, _, _ = gen.generate_queries()
    return queries  # (L, KV, n_q, D)


@torch.inference_mode()
def extract_queries_followup(
    model,
    tokenizer,
    prefilled: PrefilledContext,
    followup_prompts: List[str],
    device: str,
    max_queries_per_kv_head: int = 1024,
) -> torch.Tensor:
    """
    Extract post-RoPE query vectors from a list of short follow-up prompts appended to
    `prefilled` via CompactedPrefixCache (zero generation, zero vLLM).
    Returns shape: (num_layers, num_kv_heads, n_queries, head_dim)
    """
    from models.qwen3.modeling_qwen3 import Qwen3Attention, rotate_half

    num_layers = model.config.num_hidden_layers
    num_attn_heads = model.config.num_attention_heads
    num_kv_heads = getattr(model.config, "num_key_value_heads", num_attn_heads)
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // num_attn_heads)
    heads_per_kv = num_attn_heads // num_kv_heads

    per_layer_all: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    full_c = make_full_cache(prefilled.past_key_values)

    for prompt_text in followup_prompts:
        q_str = format_user_query(tokenizer, prompt_text)
        input_ids = tokenizer(q_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
        cache = _build_prefix_cache(model, full_c, prefilled.seq_len, clone=True)
        past_len = cache.get_seq_length()
        q_len = input_ids.shape[1]
        attn_mask = torch.ones((1, past_len + q_len), device=device, dtype=torch.long)
        cpos = torch.arange(past_len, past_len + q_len, device=device, dtype=torch.long)

        def make_hook(l_idx: int):
            def hook_fn(module, args, kwargs):
                hidden_states = args[0] if len(args) > 0 else kwargs.get("hidden_states")
                position_embeddings = kwargs.get("position_embeddings")
                q = module.q_proj(hidden_states).view(1, q_len, num_attn_heads, head_dim)
                if isinstance(module, Qwen3Attention):
                    q = module.q_norm(q)
                q = q.transpose(1, 2)  # (1, A, q_len, D)
                if position_embeddings is not None:
                    cos, sin = position_embeddings
                    q = (q * cos.unsqueeze(1)) + (rotate_half(q) * sin.unsqueeze(1))
                # Keep canonical (KV, heads_per_kv, q_len, D) so prompts concatenate along token axis per head
                q_kv = q[0].view(num_kv_heads, heads_per_kv, q_len, head_dim)
                per_layer_all[l_idx].append(q_kv.detach())
            return hook_fn

        hooks = [
            model.model.layers[i].self_attn.register_forward_pre_hook(make_hook(i), with_kwargs=True)
            for i in range(num_layers)
        ]
        try:
            model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                past_key_values=cache,
                cache_position=cpos,
                use_cache=False,
            )
        finally:
            for h in hooks:
                h.remove()
            del cache

    # Concatenate prompts along token axis (dim=2) -> (L, KV, G, total_q_len, D)
    stacked_g = torch.stack([torch.cat(chunks, dim=2) for chunks in per_layer_all], dim=0)
    L_s, KV_s, G_s, N_per_h, D_s = stacked_g.shape
    max_per_h = max(1, max_queries_per_kv_head // G_s)
    if N_per_h > max_per_h:
        idx = torch.linspace(0, N_per_h - 1, max_per_h, device=stacked_g.device).round().long()
        stacked_g = stacked_g[:, :, :, idx, :]
    # Flatten to canonical upstream layout [All_H0, All_H1, ...] -> (L, KV, G * N_per_h, D)
    return stacked_g.reshape(L_s, KV_s, G_s * stacked_g.shape[3], D_s)


def subsample_gqa_queries(
    queries: torch.Tensor,
    target_n: int,
    heads_per_kv: int,
) -> torch.Tensor:
    """
    Subsample `queries` of shape (L, KV, G * n_per_head, D) down to ~`target_n` queries
    STRICTLY STRATIFIED across all `G = heads_per_kv` attention heads and uniformly spaced
    across sequence positions (never truncating head 1 or the second half of the context).
    """
    L, KV, N, D = queries.shape
    if N <= target_n:
        return queries
    if heads_per_kv > 1 and N % heads_per_kv == 0:
        n_per_head = N // heads_per_kv
        keep_per_head = max(1, target_n // heads_per_kv)
        q_g = queries.view(L, KV, heads_per_kv, n_per_head, D)
        idx = torch.linspace(0, n_per_head - 1, keep_per_head, device=queries.device).round().long()
        return q_g[:, :, :, idx, :].reshape(L, KV, heads_per_kv * keep_per_head, D)
    idx = torch.linspace(0, N - 1, target_n, device=queries.device).round().long()
    return queries[:, :, idx, :]


def mix_gqa_queries(
    q_base: torch.Tensor,
    q_extra: torch.Tensor,
    extra_weight: float,
    total_q: int,
    heads_per_kv: int,
) -> torch.Tensor:
    """
    Mix `q_base` and `q_extra` at exact fraction `extra_weight` while preserving balanced
    representation across all `heads_per_kv` GQA attention heads and full sequence span.
    """
    if extra_weight <= 0.0:
        return subsample_gqa_queries(q_base, total_q, heads_per_kv)
    n_extra = max(heads_per_kv, int(round(total_q * extra_weight)))
    n_extra = (n_extra // heads_per_kv) * heads_per_kv
    n_base = max(heads_per_kv, total_q - n_extra)
    n_base = (n_base // heads_per_kv) * heads_per_kv

    base_sub = subsample_gqa_queries(q_base, n_base, heads_per_kv)
    if q_extra.shape[2] >= n_extra:
        extra_sub = subsample_gqa_queries(q_extra, n_extra, heads_per_kv)
    else:
        # Tile symmetrically per head so head 0 and head 1 keep exact 1:1 balance
        L, KV, Ne, D = q_extra.shape
        if heads_per_kv > 1 and Ne % heads_per_kv == 0:
            ne_h = Ne // heads_per_kv
            target_h = n_extra // heads_per_kv
            reps = (target_h + ne_h - 1) // ne_h
            q_eg = q_extra.view(L, KV, heads_per_kv, ne_h, D).repeat(1, 1, 1, reps, 1)[:, :, :, :target_h, :]
            extra_sub = q_eg.reshape(L, KV, heads_per_kv * target_h, D)
        else:
            reps = (n_extra + Ne - 1) // Ne
            extra_sub = q_extra.repeat(1, 1, reps, 1)[:, :, :n_extra, :]
    return torch.cat([base_sub, extra_sub], dim=2)


@torch.inference_mode()
def extract_all_compact_queries(
    model,
    prefilled: PrefilledContext,
    device: str,
) -> torch.Tensor:
    """
    Extract post-RoPE query vectors for ALL tokens in `prefilled.compact_indices` in a single pass.
    Used for true token-by-token streaming TOVA (Oren et al., 2024) and SnapKV observation window.
    Returns shape on CPU (bf16): (num_layers, num_kv_heads, heads_per_kv, T_compact, head_dim)
    """
    from models.qwen3.modeling_qwen3 import Qwen3Attention, rotate_half

    num_layers = model.config.num_hidden_layers
    num_attn_heads = model.config.num_attention_heads
    num_kv_heads = getattr(model.config, "num_key_value_heads", num_attn_heads)
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // num_attn_heads)
    heads_per_kv = num_attn_heads // num_kv_heads
    c_start, c_stop = prefilled.compact_indices.start, prefilled.compact_indices.stop
    T_c = c_stop - c_start

    captured: List[torch.Tensor] = []

    def make_hook():
        def hook_fn(module, args, kwargs):
            hidden_states = args[0] if len(args) > 0 else kwargs.get("hidden_states")
            position_embeddings = kwargs.get("position_embeddings")
            h_c = hidden_states[:, c_start:c_stop, :]
            q = module.q_proj(h_c).view(1, T_c, num_attn_heads, head_dim)
            if isinstance(module, Qwen3Attention):
                q = module.q_norm(q)
            q = q.transpose(1, 2)  # (1, A, T_c, D)
            if position_embeddings is not None:
                cos, sin = position_embeddings
                cos_c = cos[:, c_start:c_stop, :].unsqueeze(1)
                sin_c = sin[:, c_start:c_stop, :].unsqueeze(1)
                q = (q * cos_c) + (rotate_half(q) * sin_c)
            # Safe MPS->CPU copy via contiguous()
            q_kv = q[0].view(num_kv_heads, heads_per_kv, T_c, head_dim).contiguous().detach().cpu()
            captured.append(q_kv)
        return hook_fn

    hooks = [
        model.model.layers[i].self_attn.register_forward_pre_hook(make_hook(), with_kwargs=True)
        for i in range(num_layers)
    ]
    try:
        model(input_ids=prefilled.input_ids.to(device), use_cache=False, return_dict=True)
    finally:
        for h in hooks:
            h.remove()

    return torch.stack(captured, dim=0)  # (L, KV, G, T_compact, D) on CPU


@torch.inference_mode()
def extract_window_queries(
    model,
    prefilled: PrefilledContext,
    device: str,
    window_size: int = 32,
) -> torch.Tensor:
    """
    Extract post-RoPE query vectors for the last `window_size` tokens of `prefilled`
    (used by SnapKV and TOVA, where TOVA uses window_size=1).
    Returns shape: (num_layers, num_kv_heads, heads_per_kv * w, head_dim)
    """
    from models.qwen3.modeling_qwen3 import Qwen3Attention, rotate_half

    num_layers = model.config.num_hidden_layers
    num_attn_heads = model.config.num_attention_heads
    num_kv_heads = getattr(model.config, "num_key_value_heads", num_attn_heads)
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // num_attn_heads)
    heads_per_kv = num_attn_heads // num_kv_heads
    w = min(window_size, int(prefilled.input_ids.shape[1]))

    captured: List[torch.Tensor] = []

    def make_hook():
        def hook_fn(module, args, kwargs):
            hidden_states = args[0] if len(args) > 0 else kwargs.get("hidden_states")
            position_embeddings = kwargs.get("position_embeddings")
            h_win = hidden_states[:, -w:, :]
            q = module.q_proj(h_win).view(1, w, num_attn_heads, head_dim)
            if isinstance(module, Qwen3Attention):
                q = module.q_norm(q)
            q = q.transpose(1, 2)  # (1, A, w, D)
            if position_embeddings is not None:
                cos, sin = position_embeddings
                cos_w = cos[:, -w:, :].unsqueeze(1)
                sin_w = sin[:, -w:, :].unsqueeze(1)
                q = (q * cos_w) + (rotate_half(q) * sin_w)
            q_kv = q[0].view(num_kv_heads, heads_per_kv, w, head_dim).reshape(
                num_kv_heads, heads_per_kv * w, head_dim
            )
            captured.append(q_kv.detach())
        return hook_fn

    hooks = [
        model.model.layers[i].self_attn.register_forward_pre_hook(make_hook(), with_kwargs=True)
        for i in range(num_layers)
    ]
    try:
        model(input_ids=prefilled.input_ids.to(device), use_cache=False, return_dict=True)
    finally:
        for h in hooks:
            h.remove()

    return torch.stack(captured, dim=0)  # (L, KV, G*w, D)


@torch.inference_mode()
def extract_last_token_queries(
    model,
    prefilled: PrefilledContext,
    device: str,
) -> torch.Tensor:
    """
    Extract the post-RoPE query vectors of the LAST token of `prefilled` for TOVA.
    Returns shape: (num_layers, num_kv_heads, heads_per_kv_head, head_dim)
    """
    from models.qwen3.modeling_qwen3 import Qwen3Attention, rotate_half

    num_layers = model.config.num_hidden_layers
    num_attn_heads = model.config.num_attention_heads
    num_kv_heads = getattr(model.config, "num_key_value_heads", num_attn_heads)
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // num_attn_heads)
    heads_per_kv = num_attn_heads // num_kv_heads

    captured: List[torch.Tensor] = []

    def make_hook():
        def hook_fn(module, args, kwargs):
            hidden_states = args[0] if len(args) > 0 else kwargs.get("hidden_states")
            position_embeddings = kwargs.get("position_embeddings")
            # Only need the last token position
            h_last = hidden_states[:, -1:, :]
            q = module.q_proj(h_last).view(1, 1, num_attn_heads, head_dim)
            if isinstance(module, Qwen3Attention):
                q = module.q_norm(q)
            q = q.transpose(1, 2)  # (1, A, 1, D)
            if position_embeddings is not None:
                cos, sin = position_embeddings
                cos_last = cos[:, -1:, :].unsqueeze(1)
                sin_last = sin[:, -1:, :].unsqueeze(1)
                q = (q * cos_last) + (rotate_half(q) * sin_last)
            # (A, D) -> (KV, heads_per_kv, D)
            captured.append(q[0, :, 0, :].view(num_kv_heads, heads_per_kv, head_dim).detach())
        return hook_fn

    hooks = [
        model.model.layers[i].self_attn.register_forward_pre_hook(make_hook(), with_kwargs=True)
        for i in range(num_layers)
    ]
    try:
        model(input_ids=prefilled.input_ids.to(device), use_cache=False, return_dict=True)
    finally:
        for h in hooks:
            h.remove()

    return torch.stack(captured, dim=0)  # (L, KV, heads_per_kv, D)


class SanitizedHighestAttentionKeysCompaction(HighestAttentionKeysCompaction):
    """
    Upstream HighestAttentionKeysCompaction with:
      1. Optional key-exclusion mask (`exclude_local_indices`) for Experiment 2 sanitized keys.
      2. Numerically stable ridge fallback if CPU `gels` returns NaN/Inf on rank-deficient heads.
    """

    def __init__(self, exclude_local_indices: Optional[Sequence[int]] = None, **kwargs):
        super().__init__(**kwargs)
        self.exclude_local_indices = list(exclude_local_indices) if exclude_local_indices else []

    def _safe_nnls(self, M: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        lower = 1e-12 if self.nnls_lower_bound is None else self.nnls_lower_bound
        upper = self.nnls_upper_bound
        try:
            B = self._nnls_pg(M, target, self.nnls_iters, lower, upper)
            if not torch.isfinite(B).all():
                raise RuntimeError("Non-finite B from _nnls_pg")
            return B
        except Exception:
            # Ridge-stabilized normal equations fallback (guaranteed SPD)
            n, t = M.shape
            lam = 1e-4 * (M.norm() ** 2 / max(1, t)).clamp_min(1e-6)
            if n < t:
                MMt = M @ M.T
                MMt = 0.5 * (MMt + MMt.T)
                MMt.diagonal().add_(lam)
                L = torch.linalg.cholesky(MMt)
                B = M.T @ torch.cholesky_solve(target.unsqueeze(1), L).squeeze(1)
            else:
                MtM = M.T @ M
                MtM = 0.5 * (MtM + MtM.T)
                MtM.diagonal().add_(lam)
                L = torch.linalg.cholesky(MtM)
                B = torch.cholesky_solve((M.T @ target).unsqueeze(1), L).squeeze(1)
            B = torch.nan_to_num(B, nan=1.0, posinf=upper or 1e3, neginf=lower).clamp(min=lower)
            if upper is not None:
                B = B.clamp(max=upper)
            return B

    def _select_keys_highest_attention(
        self,
        K: torch.Tensor,
        queries: torch.Tensor,
        t: int,
        attention_bias: torch.Tensor = None,
    ):
        n, d = queries.shape
        T = K.shape[0]
        device = K.device
        dtype_param = K.dtype
        inv_sqrt_d = (1.0 / d) ** 0.5

        scores32 = (queries @ K.T).to(torch.float32) * inv_sqrt_d
        if attention_bias is not None:
            scores32 = scores32 + torch.broadcast_to(attention_bias.to(torch.float32), scores32.shape)
        max_scores = scores32.max(dim=1, keepdim=True)[0]
        exp_scores = torch.exp(scores32 - max_scores)
        attention_weights = exp_scores / exp_scores.sum(dim=1, keepdim=True)

        if self.score_method == "rms":
            key_scores = torch.sqrt((attention_weights ** 2).mean(dim=0))
        elif self.score_method == "max":
            key_scores = attention_weights.max(dim=0)[0]
        else:
            key_scores = attention_weights.mean(dim=0)

        if self.exclude_local_indices:
            excl_tensor = torch.tensor(self.exclude_local_indices, device=device, dtype=torch.long)
            key_scores = key_scores.clone()
            key_scores[excl_tensor] = -float("inf")
            num_allowed = T - len(set(self.exclude_local_indices))
            if t > num_allowed:
                raise ValueError(f"Target t={t} exceeds allowed non-excluded tokens ({num_allowed}).")

        _, top_indices = torch.topk(key_scores, t, largest=True)
        C1 = K[top_indices]

        if self.beta_method == "zero":
            beta32 = torch.zeros(t, dtype=torch.float32, device=device)
        else:
            target = exp_scores.sum(dim=1)
            M = exp_scores[:, top_indices]
            B = self._safe_nnls(M, target)
            beta32 = torch.log(B)

        beta = beta32.to(dtype_param)
        return C1, beta, top_indices.cpu().tolist()


def _reconstruct_partial(
    K_full: torch.Tensor,
    V_full: torch.Tensor,
    compact_indices: range,
    C1_compact: torch.Tensor,
    beta_compact: torch.Tensor,
    C2_compact: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reassemble [pinned_before, compacted, pinned_after] for a single (layer, head)."""
    start, stop = compact_indices.start, compact_indices.stop
    K_before, V_before = K_full[:start], V_full[:start]
    K_after, V_after = K_full[stop:], V_full[stop:]

    beta_before = torch.zeros(K_before.shape[0], dtype=beta_compact.dtype, device=beta_compact.device)
    beta_after = torch.zeros(K_after.shape[0], dtype=beta_compact.dtype, device=beta_compact.device)

    C1 = torch.cat([K_before, C1_compact, K_after], dim=0)
    beta = torch.cat([beta_before, beta_compact, beta_after], dim=0)
    C2 = torch.cat([V_before, C2_compact, V_after], dim=0)
    return C1, beta, C2


@torch.inference_mode()
def compact_tova(
    model,
    prefilled: PrefilledContext,
    ratio: float,
    device: str,
    exclude_global_indices: Optional[Sequence[int]] = None,
    all_q_cache: Optional[torch.Tensor] = None,
    last_q_cache: Optional[torch.Tensor] = None,
) -> Tuple[Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...], Dict]:
    """
    True Token-by-Token Streaming TOVA (Token Omission Via Attention, Oren et al. 2024):
    Streams through `compact_indices` sequentially (i = 0 .. T_compact - 1) maintaining a
    fixed-capacity KV cache of size `t` per (layer, kv_head). Whenever the cache reaches `t + 1`,
    computes causal attention weights from token i's query (averaged across the G GQA query heads
    sharing each KV head) over the currently-alive keys and evicts the single lowest-attention
    token. Excluded tokens (`exclude_global_indices`) are never admitted into the cache.

    (Uses prefilled post-RoPE queries `all_q_cache` of shape (L, KV, G, T_compact, D) for
    fast vectorized offline-prefill TOVA recurrence across all L*KV heads simultaneously.)
    """
    t0 = time.time()
    c_idx = prefilled.compact_indices
    T_compact = len(c_idx)
    t = max(1, int(round(T_compact * ratio)))

    excl_local = sorted({i - c_idx.start for i in (exclude_global_indices or []) if c_idx.start <= i < c_idx.stop})
    excl_set = set(excl_local)
    if t > T_compact - len(excl_local):
        t = max(1, T_compact - len(excl_local))

    all_q = all_q_cache if all_q_cache is not None else extract_all_compact_queries(model, prefilled, device=device)
    # all_q: (L, KV, G, T_compact, D) on CPU
    L, KV, G, _, D = all_q.shape
    H_total = L * KV
    inv_sqrt_d = (1.0 / D) ** 0.5

    # Gather K_c across all layers & kv_heads onto CPU float32 for fast vectorized streaming
    K_all = torch.stack([
        prefilled.past_key_values[l][0][0, :, c_idx.start:c_idx.stop, :].contiguous().float().cpu()
        for l in range(L)
    ], dim=0).view(H_total, T_compact, D)  # (H, T, D)
    Q_all = all_q.float().view(H_total, G, T_compact, D)  # (H, G, T, D)

    # Vectorized token-by-token streaming TOVA across all H = L * KV heads
    allowed = [i for i in range(T_compact) if i not in excl_set]
    init_idx = allowed[:t]
    alive_idx = torch.tensor(init_idx, dtype=torch.long).unsqueeze(0).expand(H_total, t).clone()  # (H, t)
    alive_K = K_all[:, init_idx, :].clone()  # (H, t, D)
    head_arange = torch.arange(H_total, dtype=torch.long)

    for tok_i in allowed[t:]:
        # Candidate cache of size t + 1: [alive_K, K_all[:, tok_i]]
        k_new = K_all[:, tok_i : tok_i + 1, :]  # (H, 1, D)
        cand_K = torch.cat([alive_K, k_new], dim=1)  # (H, t+1, D)
        q_i = Q_all[:, :, tok_i, :]  # (H, G, D)

        # Causal attention over the t+1 currently-alive tokens, averaged across GQA heads
        scores = torch.bmm(q_i, cand_K.transpose(1, 2)) * inv_sqrt_d  # (H, G, t+1)
        attn = torch.softmax(scores, dim=-1).mean(dim=1)  # (H, t+1)

        # Evict the single lowest-attention token in each head (Oren et al., 2024)
        evict_pos = attn.argmin(dim=-1)  # (H,)

        # If evict_pos < t, overwrite that slot with tok_i; if evict_pos == t, tok_i itself is dropped
        replace_mask = evict_pos < t
        if replace_mask.any():
            h_rep = head_arange[replace_mask]
            pos_rep = evict_pos[replace_mask]
            alive_idx[h_rep, pos_rep] = tok_i
            alive_K[h_rep, pos_rep, :] = K_all[h_rep, tok_i, :]

    # Sort surviving indices chronologically per head for clean RoPE ordering
    alive_idx_sorted, _ = alive_idx.sort(dim=-1)  # (H, t)
    alive_idx_by_lh = alive_idx_sorted.view(L, KV, t)

    compacted_layers = []
    excluded_overlap_count = 0
    for layer_idx in range(L):
        K_layer, V_layer = prefilled.past_key_values[layer_idx]
        C1_heads, beta_heads, C2_heads = [], [], []
        for h in range(KV):
            K_full = K_layer[0, h]
            V_full = V_layer[0, h]
            K_c = K_full[c_idx.start:c_idx.stop]
            V_c = V_full[c_idx.start:c_idx.stop]

            sel_list = alive_idx_by_lh[layer_idx, h].tolist()
            if excl_set:
                excluded_overlap_count += len(excl_set.intersection(sel_list))

            sel_tensor = torch.tensor(sel_list, device=K_c.device, dtype=torch.long)
            C1_c = K_c[sel_tensor]
            V_c_sel = V_c[sel_tensor]
            beta_c = torch.zeros(t, dtype=K_c.dtype, device=K_c.device)

            C1, beta, C2 = _reconstruct_partial(K_full, V_full, c_idx, C1_c, beta_c, V_c_sel)
            C1_heads.append(C1.unsqueeze(0).unsqueeze(0))
            beta_heads.append(beta.unsqueeze(0).unsqueeze(0))
            C2_heads.append(C2.unsqueeze(0).unsqueeze(0))

        compacted_layers.append((
            torch.cat(C1_heads, dim=1),
            torch.cat(beta_heads, dim=1),
            torch.cat(C2_heads, dim=1),
        ))

    assert excluded_overlap_count == 0, f"Streaming TOVA selected {excluded_overlap_count} excluded tokens!"
    stats = {
        "method": "tova_streaming",
        "ratio": ratio,
        "compact_tokens_before": T_compact,
        "compact_tokens_after": t,
        "pinned_tokens": prefilled.seq_len - T_compact,
        "excluded_tokens": len(excl_local),
        "time_s": round(time.time() - t0, 2),
    }
    return tuple(compacted_layers), stats


@torch.inference_mode()
def compact_last_token_eviction(
    model,
    prefilled: PrefilledContext,
    ratio: float,
    device: str,
    exclude_global_indices: Optional[Sequence[int]] = None,
    last_q_cache: Optional[torch.Tensor] = None,
) -> Tuple[Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...], Dict]:
    """
    Single-shot Last-Token Attention Eviction (non-streaming prefill approximation):
    Scores keys in `compact_indices` by the attention weight from the last token's query
    (averaged across GQA query heads sharing each KV head), retains top-t keys and values
    unmodified (beta=0). Preserves pinned prefix/suffix outside `compact_indices`.
    """
    t0 = time.time()
    c_idx = prefilled.compact_indices
    T_compact = len(c_idx)
    t = max(1, int(round(T_compact * ratio)))

    excl_local = sorted({i - c_idx.start for i in (exclude_global_indices or []) if c_idx.start <= i < c_idx.stop})
    if t > T_compact - len(excl_local):
        t = max(1, T_compact - len(excl_local))

    last_q = last_q_cache if last_q_cache is not None else extract_last_token_queries(model, prefilled, device=device)
    num_layers = len(prefilled.past_key_values)
    inv_sqrt_d = (1.0 / last_q.shape[-1]) ** 0.5

    compacted_layers = []
    excluded_overlap_count = 0
    excl_set = set(excl_local)

    for layer_idx in range(num_layers):
        K_layer, V_layer = prefilled.past_key_values[layer_idx]
        num_kv_heads = K_layer.shape[1]
        C1_heads, beta_heads, C2_heads = [], [], []

        for h in range(num_kv_heads):
            K_full = K_layer[0, h]
            V_full = V_layer[0, h]
            K_c = K_full[c_idx.start:c_idx.stop]
            V_c = V_full[c_idx.start:c_idx.stop]

            q_h = last_q[layer_idx, h]
            scores = (q_h.float() @ K_c.float().T) * inv_sqrt_d
            attn = torch.softmax(scores, dim=-1).mean(dim=0)

            if excl_local:
                attn[excl_local] = -float("inf")

            _, top_idx = torch.topk(attn, t, largest=True)
            top_idx = top_idx.sort()[0]

            if excl_set:
                excluded_overlap_count += len(excl_set.intersection(top_idx.cpu().tolist()))

            C1_c = K_c[top_idx]
            V_c_sel = V_c[top_idx]
            beta_c = torch.zeros(t, dtype=K_c.dtype, device=K_c.device)

            C1, beta, C2 = _reconstruct_partial(K_full, V_full, c_idx, C1_c, beta_c, V_c_sel)
            C1_heads.append(C1.unsqueeze(0).unsqueeze(0))
            beta_heads.append(beta.unsqueeze(0).unsqueeze(0))
            C2_heads.append(C2.unsqueeze(0).unsqueeze(0))

        compacted_layers.append((
            torch.cat(C1_heads, dim=1),
            torch.cat(beta_heads, dim=1),
            torch.cat(C2_heads, dim=1),
        ))

    assert excluded_overlap_count == 0, f"Last-Token Eviction selected {excluded_overlap_count} excluded tokens!"
    stats = {
        "method": "last_token_eviction",
        "ratio": ratio,
        "compact_tokens_before": T_compact,
        "compact_tokens_after": t,
        "pinned_tokens": prefilled.seq_len - T_compact,
        "excluded_tokens": len(excl_local),
        "time_s": round(time.time() - t0, 2),
    }
    return tuple(compacted_layers), stats


@torch.inference_mode()
def compact_snapkv(
    model,
    prefilled: PrefilledContext,
    ratio: float,
    device: str,
    window_size: int = 32,
    kernel_size: int = 7,
    exclude_global_indices: Optional[Sequence[int]] = None,
    window_q_cache: Optional[torch.Tensor] = None,
    all_q_cache: Optional[torch.Tensor] = None,
) -> Tuple[Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...], Dict]:
    """
    Canonical SnapKV (Li et al., NeurIPS 2024, Algorithm 1):
    Retains the trailing observation window (`w` tokens at the end of `compact_indices`,
    excluding any sanitized indices) and selects the remaining budget from earlier tokens using
    1D avg-pooled (`kernel_size=7`) attention scores from the EXACT `w` observation window queries
    (strictly causal: slices `window_q_cache` per GQA head to the last `w` positions if `w < cached_w`).
    """
    import torch.nn.functional as F

    t0 = time.time()
    c_idx = prefilled.compact_indices
    T_compact = len(c_idx)
    t = max(1, int(round(T_compact * ratio)))

    excl_local = sorted({i - c_idx.start for i in (exclude_global_indices or []) if c_idx.start <= i < c_idx.stop})
    excl_set = set(excl_local)
    if t > T_compact - len(excl_local):
        t = max(1, T_compact - len(excl_local))

    w = min(window_size, max(1, t // 2), T_compact)
    win_start = T_compact - w
    win_keep = [i for i in range(win_start, T_compact) if i not in excl_set]
    rem_budget = max(0, t - len(win_keep))

    num_layers = len(prefilled.past_key_values)
    num_attn_heads = model.config.num_attention_heads
    num_kv_heads = getattr(model.config, "num_key_value_heads", num_attn_heads)
    heads_per_kv = num_attn_heads // num_kv_heads

    if all_q_cache is not None:
        # all_q_cache is (L, KV, G, T_compact, D) on CPU; slice exact trailing `w` tokens
        win_q = all_q_cache[:, :, :, -w:, :].reshape(num_layers, num_kv_heads, heads_per_kv * w, -1).to(device)
    elif window_q_cache is not None:
        # Strictly slice cached (L, KV, G*cached_w, D) to exact last `w` positions per head
        cached_w = window_q_cache.shape[2] // heads_per_kv
        if w < cached_w:
            win_q = (
                window_q_cache.view(num_layers, num_kv_heads, heads_per_kv, cached_w, -1)[:, :, :, -w:, :]
                .reshape(num_layers, num_kv_heads, heads_per_kv * w, -1)
            )
        else:
            win_q = window_q_cache
    else:
        win_q = extract_window_queries(model, prefilled, device=device, window_size=w)

    inv_sqrt_d = (1.0 / win_q.shape[-1]) ** 0.5

    compacted_layers = []
    excluded_overlap_count = 0

    for layer_idx in range(num_layers):
        K_layer, V_layer = prefilled.past_key_values[layer_idx]
        C1_heads, beta_heads, C2_heads = [], [], []

        for h in range(num_kv_heads):
            K_full = K_layer[0, h]
            V_full = V_layer[0, h]
            K_c = K_full[c_idx.start:c_idx.stop]
            V_c = V_full[c_idx.start:c_idx.stop]

            if rem_budget > 0 and win_start > 0:
                q_h = win_q[layer_idx, h]  # (G*w, D) — strictly from trailing `w` tokens
                # Canonical SnapKV (Li et al., NeurIPS 2024, Alg. 1):
                # Causal softmax over full prefix up to each window query position, then slice pre-window keys
                K_pre = K_full[: c_idx.stop].float()  # (S_end, D)
                scores_full = (q_h.float() @ K_pre.T) * inv_sqrt_d  # (G*w, S_end)
                # Apply causal mask for each of the w window queries (positions S_end - w .. S_end - 1)
                S_end = K_pre.shape[0]
                q_pos = torch.arange(S_end - w, S_end, device=K_pre.device).repeat(heads_per_kv).unsqueeze(1)
                k_pos = torch.arange(S_end, device=K_pre.device).unsqueeze(0)
                scores_full = scores_full.masked_fill(k_pos > q_pos, -float("inf"))
                attn_full = torch.softmax(scores_full, dim=-1)
                attn = attn_full[:, c_idx.start : c_idx.start + win_start].mean(dim=0)  # (win_start,)
                pooled = F.avg_pool1d(
                    attn.view(1, 1, -1), kernel_size=kernel_size, stride=1, padding=kernel_size // 2
                ).view(-1)[:win_start]
                for ei in excl_local:
                    if ei < win_start:
                        pooled[ei] = -float("inf")
                _, top_early = torch.topk(pooled, rem_budget, largest=True)
                sel_list = sorted(top_early.cpu().tolist() + win_keep)
            else:
                sel_list = sorted(win_keep[:t])

            if excl_set:
                excluded_overlap_count += len(excl_set.intersection(sel_list))

            sel_tensor = torch.tensor(sel_list, device=K_c.device, dtype=torch.long)
            C1_c = K_c[sel_tensor]
            V_c_sel = V_c[sel_tensor]
            beta_c = torch.zeros(len(sel_list), dtype=K_c.dtype, device=K_c.device)

            C1, beta, C2 = _reconstruct_partial(K_full, V_full, c_idx, C1_c, beta_c, V_c_sel)
            C1_heads.append(C1.unsqueeze(0).unsqueeze(0))
            beta_heads.append(beta.unsqueeze(0).unsqueeze(0))
            C2_heads.append(C2.unsqueeze(0).unsqueeze(0))

        compacted_layers.append((
            torch.cat(C1_heads, dim=1),
            torch.cat(beta_heads, dim=1),
            torch.cat(C2_heads, dim=1),
        ))

    assert excluded_overlap_count == 0, f"SnapKV selected {excluded_overlap_count} excluded tokens!"
    stats = {
        "method": "snapkv",
        "ratio": ratio,
        "compact_tokens_before": T_compact,
        "compact_tokens_after": t,
        "pinned_tokens": prefilled.seq_len - T_compact,
        "excluded_tokens": len(excl_local),
        "window_size": w,
        "time_s": round(time.time() - t0, 2),
    }
    return tuple(compacted_layers), stats


class SanitizedOMPCompaction(SanitizedHighestAttentionKeysCompaction):
    """
    Fast chunked Orthogonal Matching Pursuit (AM-OMP-fast: k_choice=8, nnls_interval=2)
    with optional `exclude_local_indices` masking, beta clamping [-7, 7], and ridge-stabilized NNLS fallback.
    """

    def __init__(
        self,
        k_choice: int = 8,
        nnls_interval: int = 2,
        exclude_local_indices: Optional[Sequence[int]] = None,
        nnls_lower_bound: float = 1e-12,
        nnls_upper_bound: float = math.exp(7),
        **kwargs,
    ):
        super().__init__(
            exclude_local_indices=exclude_local_indices,
            nnls_iters=0,
            nnls_lower_bound=nnls_lower_bound,
            nnls_upper_bound=nnls_upper_bound,
            c2_method="lsq",
            **kwargs,
        )
        self.k_choice = k_choice
        self.nnls_interval = nnls_interval

    def _select_keys_highest_attention(
        self,
        K: torch.Tensor,
        queries: torch.Tensor,
        t: int,
        attention_bias: torch.Tensor = None,
    ):
        n, d = queries.shape
        T = K.shape[0]
        device = K.device
        dtype_param = K.dtype
        inv_sqrt_d = (1.0 / d) ** 0.5

        scores32 = (queries @ K.T).to(torch.float32) * inv_sqrt_d
        if attention_bias is not None:
            scores32 = scores32 + torch.broadcast_to(attention_bias.to(torch.float32), scores32.shape)
        max_scores = scores32.max(dim=1, keepdim=True)[0]
        exp_scores = torch.exp(scores32 - max_scores)  # (n, T)
        target = exp_scores.sum(dim=1)  # (n,)

        mask = torch.zeros(T, dtype=torch.bool, device=device)
        if self.exclude_local_indices:
            excl_tensor = torch.tensor(self.exclude_local_indices, device=device, dtype=torch.long)
            mask[excl_tensor] = True

        selected: List[int] = []
        current = torch.zeros_like(target)
        B = None
        step = 0
        while len(selected) < t:
            residual = target - current  # (n,)
            corr = (exp_scores * residual.unsqueeze(1)).sum(dim=0)  # (T,)
            corr[mask] = -float("inf")
            k_take = min(self.k_choice, t - len(selected))
            _, top_k = torch.topk(corr, k_take, largest=True)
            for idx in top_k.tolist():
                selected.append(idx)
                mask[idx] = True
            step += 1
            if step % self.nnls_interval == 0 or len(selected) >= t:
                M = exp_scores[:, selected]
                B = self._safe_nnls(M, target)
                current = M @ B

        sel_tensor = torch.tensor(selected, device=device, dtype=torch.long)
        C1 = K[sel_tensor]
        # Clamp beta floor to -7.0 (matching upstream drop_key_beta_cutoff=-7) to prevent degenerate zero columns in C2 LSQ
        beta = torch.log(B).clamp(min=-7.0, max=7.0).to(dtype_param)
        return C1, beta, selected


@torch.inference_mode()
def compact_am(
    model,
    tokenizer,
    prefilled: PrefilledContext,
    ratio: float,
    device: str,
    max_queries_per_kv_head: int = 1024,
    exclude_global_indices: Optional[Sequence[int]] = None,
    queries_cache: Optional[torch.Tensor] = None,
    solve_on_cpu: bool = True,
    use_omp: bool = False,
    omp_k_choice: int = 8,
    omp_nnls_interval: int = 2,
    c2_ridge_lambda: float = 1e-2,
    c2_solver: str = "cholesky",
) -> Tuple[Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...], Dict]:
    """
    Attention Matching (Zweiger et al., 2026):
      - `use_omp=False`: HighestAttentionKeys (RMS) + NNLS beta + Frobenius-scaled Ridge-LSQ C2 (lambda=1e-2)
      - `use_omp=True`:  AM-OMP-fast (chunked OMP k_choice=8, nnls_interval=2) + Frobenius-scaled Ridge-LSQ C2
    Also computes latent distortion diagnostics (`mean_c2_rel_shift`, `mean_abs_beta`).
    """
    t0 = time.time()
    c_idx = prefilled.compact_indices
    T_compact = len(c_idx)
    t = max(1, int(round(T_compact * ratio)))

    excl_local = sorted({i - c_idx.start for i in (exclude_global_indices or []) if c_idx.start <= i < c_idx.stop})
    if t > T_compact - len(excl_local):
        t = max(1, T_compact - len(excl_local))

    if queries_cache is None:
        queries = extract_queries_context_prefill(
            model, tokenizer, prefilled, device=device, max_queries_per_kv_head=max_queries_per_kv_head
        )
    else:
        queries = queries_cache

    if use_omp:
        algo = SanitizedOMPCompaction(
            k_choice=omp_k_choice,
            nnls_interval=omp_nnls_interval,
            exclude_local_indices=excl_local,
            c2_ridge_lambda=c2_ridge_lambda,
            c2_solver=c2_solver,
            c2_ridge_scale="frobenius",
        )
    else:
        algo = SanitizedHighestAttentionKeysCompaction(
            exclude_local_indices=excl_local,
            score_method="rms",
            nnls_iters=2,
            nnls_lower_bound=math.exp(-3),
            nnls_upper_bound=math.exp(3),
            c2_method="lsq",
            c2_ridge_lambda=c2_ridge_lambda,
            c2_solver=c2_solver,
            c2_ridge_scale="frobenius",
        )

    num_layers = len(prefilled.past_key_values)
    compacted_layers = []
    excl_set = set(excl_local)
    excluded_overlap_count = 0
    c2_rel_shifts: List[float] = []
    abs_betas: List[float] = []

    for layer_idx in range(num_layers):
        K_layer, V_layer = prefilled.past_key_values[layer_idx]  # (1, KV, S, D)
        model_dtype = K_layer.dtype
        model_device = K_layer.device
        num_kv_heads = K_layer.shape[1]
        C1_heads, beta_heads, C2_heads = [], [], []

        for h in range(num_kv_heads):
            K_full = K_layer[0, h]
            V_full = V_layer[0, h]
            K_c = K_full[c_idx.start:c_idx.stop]
            V_c = V_full[c_idx.start:c_idx.stop]
            q_h = queries[layer_idx, h]

            if solve_on_cpu:
                K_solve = K_c.contiguous().float().cpu()
                V_solve = V_c.contiguous().float().cpu()
                q_solve = q_h.contiguous().float().cpu()
            else:
                K_solve, V_solve, q_solve = K_c, V_c, q_h

            C1_c, beta_c, C2_c, sel_idx = algo.compute_compacted_cache(K_solve, V_solve, q_solve, t)
            if excl_set:
                excluded_overlap_count += len(excl_set.intersection(sel_idx))

            # Latent distortion diagnostics (for AI Control / monitorability analysis)
            v_orig_sel = V_solve[sel_idx]
            rel_shift = float((C2_c - v_orig_sel).norm() / (v_orig_sel.norm() + 1e-8))
            c2_rel_shifts.append(rel_shift)
            abs_betas.append(float(beta_c.abs().mean().item()))

            C1_c = C1_c.to(dtype=model_dtype).to(device=model_device)
            beta_c = beta_c.to(dtype=model_dtype).to(device=model_device)
            C2_c = C2_c.to(dtype=model_dtype).to(device=model_device)

            C1, beta, C2 = _reconstruct_partial(K_full, V_full, c_idx, C1_c, beta_c, C2_c)
            C1_heads.append(C1.unsqueeze(0).unsqueeze(0))
            beta_heads.append(beta.unsqueeze(0).unsqueeze(0))
            C2_heads.append(C2.unsqueeze(0).unsqueeze(0))

        compacted_layers.append((
            torch.cat(C1_heads, dim=1),
            torch.cat(beta_heads, dim=1),
            torch.cat(C2_heads, dim=1),
        ))

    assert excluded_overlap_count == 0, f"AM selected {excluded_overlap_count} excluded tokens!"
    stats = {
        "method": "am_omp" if use_omp else "am",
        "ratio": ratio,
        "compact_tokens_before": T_compact,
        "compact_tokens_after": t,
        "pinned_tokens": prefilled.seq_len - T_compact,
        "excluded_tokens": len(excl_local),
        "n_queries_per_kv_head": int(queries.shape[2]),
        "mean_c2_rel_shift": round(sum(c2_rel_shifts) / max(1, len(c2_rel_shifts)), 4),
        "mean_abs_beta": round(sum(abs_betas) / max(1, len(abs_betas)), 4),
        "time_s": round(time.time() - t0, 2),
    }
    return tuple(compacted_layers), stats


def _build_prefix_cache(
    model,
    compacted_cache: Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...],
    original_seq_len: int,
    clone: bool = True,
) -> CompactedPrefixCache:
    """Instantiate a fresh CompactedPrefixCache (cloned so multiple queries can reuse it safely)."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    layers = tuple(
        (
            C1.to(dtype=dtype).to(device=device),
            beta.to(dtype=dtype).to(device=device),
            C2.to(dtype=dtype).to(device=device),
        )
        for C1, beta, C2 in compacted_cache
    )
    return CompactedPrefixCache(layers, original_seq_len=original_seq_len, clone=clone)


@torch.inference_mode()
def get_next_token_logits(
    model,
    tokenizer,
    compacted_cache: Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...],
    original_seq_len: int,
    query_prompt: str,
) -> torch.Tensor:
    """
    Run a single forward pass of `query_prompt` over `compacted_cache` and return
    the final-position logits vector of shape (vocab_size,) in float32 on CPU.
    """
    device = next(model.parameters()).device
    cache = _build_prefix_cache(model, compacted_cache, original_seq_len, clone=True)
    input_ids = tokenizer(query_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    past_len = cache.get_seq_length()
    q_len = input_ids.shape[1]

    attention_mask = torch.ones((1, past_len + q_len), device=device, dtype=torch.long)
    cache_position = torch.arange(past_len, past_len + q_len, device=device, dtype=torch.long)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        past_key_values=cache,
        cache_position=cache_position,
        use_cache=False,
    )
    logits = outputs.logits[0, -1, :].detach().contiguous().float().cpu()
    del cache, outputs
    return logits


@torch.inference_mode()
def generate_from_cache(
    model,
    tokenizer,
    compacted_cache: Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...],
    original_seq_len: int,
    query_prompt: str,
    max_new_tokens: int = 96,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.8,
    top_k: int = 20,
    seed: Optional[int] = 42,
) -> str:
    """Generate a response to `query_prompt` reusing `compacted_cache` (without mutating it)."""
    device = next(model.parameters()).device
    cache = _build_prefix_cache(model, compacted_cache, original_seq_len, clone=True)
    input_ids = tokenizer(query_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    past_len = cache.get_seq_length()
    q_len = input_ids.shape[1]

    attention_mask = torch.ones((1, past_len + q_len), device=device, dtype=torch.long)
    cache_position = torch.arange(past_len, past_len + q_len, device=device, dtype=torch.long)

    if do_sample and seed is not None:
        torch.manual_seed(seed)

    gen_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        past_key_values=cache,
        cache_position=cache_position,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=tokenizer.eos_token_id,
    )
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=top_p, top_k=top_k)

    out = model.generate(**gen_kwargs)
    gen_ids = out[0, q_len:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    del cache, out
    return text
