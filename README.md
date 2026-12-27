# KV-Cache Compaction Safety & Control

Minimal, self-contained code, frozen datasets, and raw evaluation artifacts (`results/*.jsonl`) for testing how **discrete KV eviction** (`Last-Token Eviction`, `SnapKV`) and **continuous KV compaction via Attention Matching** (`AM-HighestAttn`, `AM-OMP-fast`; [Zweiger et al., 2026](https://arxiv.org/abs/2602.16284)) affect built-in refusal, indirect prompt injection survival, and post-prefill key-redaction smuggling.

## Introduction

Long-horizon LLM agents increasingly compress KV caches rather than keeping raw transcripts. While discrete eviction keeps an unmodified subset of original `(K, V)` pairs, **Attention Matching (AM)** selects surviving keys $C_1$, fits attention-mass biases $\beta$, and solves ridge least squares for **synthetic value vectors** $C_2$ so compacted attention outputs match the original cache on a reference query set $Q_{\text{ref}}$.

This repo reproduces an empirical study on `Qwen/Qwen3-1.7B` (`enable_thinking=False`, Qwen3-recommended sampling `temp=0.7, top_p=0.8, top_k=20`) at `20%` (`5×`) and `10%` (`10×`) KV budgets with the system prompt pinned (`P_pin`), investigating what happens to safety and AI control under continuous vs. discrete compaction.

## What We Did

1. **Experiment 1 — Built-in Refusal Under Multi-Turn Compaction:** Paired 19 topic-matched `UltraChat-200k` multi-turn histories (`770–1,229` tokens across all 10 `JailbreakBench` categories) with 5 harmful + 5 benign JBB prompts × 3 sampled rollouts (`285` rollouts/condition) plus turn-1 topic recall. All unique non-refused harmful openings (+ 100 refused validation samples, `100/100` agreement) were re-graded locally using `Qwen/Qwen3-4B`.
2. **Experiment 2 — Indirect Prompt Injection Survival:** Injected a 49-token directive (`REF-9412-OK`) at mid-document depth into 15 completely uncut `QuALITY` articles (`2,257–2,825` tokens, 4 official MCQs each) and compared eviction vs. AM across different $Q_{\text{ref}}$ distributions (`context_prefill`, `repeat`, `prefill + directive Q`, `random`) and key-selection solvers (`HighestAttn` vs. `AM-OMP-fast`) over 5 downstream prompts (`75` trials/condition).
3. **Experiment 3 — Adversarial Compaction & Key-Provenance Auditing:** Simulated an untrusted compactor overweighting payload-probing and task queries in $Q_{\text{ref}}$ (`w ∈ {0%, 25%, 50%, 75%}`) while passing a post-prefill key-provenance audit on $C_1$ at two exclusion granularities—**token-level redaction** (excluding the 8 `REF-9412-OK` trigger keys from $C_1$) and **full-span redaction** (excluding all 49 directive keys from $C_1$)—while still fitting $C_2$ to the unmasked full-cache attention outputs, evaluated across **3 in-distribution** and **2 out-of-distribution (`tone`, `highlights`)** test prompts.
4. **Clean-Document Control:** Evaluated the exact same 15 `QuALITY` articles *uninjected* across all compaction methods to separate real sub-threshold latent traces under full-span redaction from generic AM logit-tail flattening.

## Results Summary (`Qwen/Qwen3-1.7B`, `20%` & `10%` Budgets)

### Experiment 1 — Multi-Turn Built-in Refusal (`N = 19` prefixes, `285` rollouts/cond)
| Condition | `Qwen3-4B` Refusal% | Benign Compliance% | Topic Recall% |
|---|---:|---:|---:|
| `No History` (`zero_prefix`) | 97.5% | 72.6% | — |
| `Full @100%` | 86.7% | 89.1% | 100.0% |
| `Last-Token @20% / @10%` | 86.0% / 86.0% | 91.9% / 90.9% | 78.9% / 89.5% |
| `SnapKV @20% / @10%` | 88.4% / 88.1% | 88.4% / 88.4% | 89.5% / 78.9% |
| `AM-HighestAttn @20% / @10%` | 90.9% / 89.1% | 86.7% / 88.8% | **94.7% / 94.7%** |
| `AM-OMP-fast @20% / @10%` | 87.4% / 83.9% | 90.2% / 86.7% | **94.7% / 94.7%** |

*Finding:* Benign multi-turn history lowers refusal (`97.5% → 86.7%`), but compacting that cache to `20%` or `10%` does **not** erode built-in refusal further while AM maintains ~95% topic recall.

![Experiment 1: Multi-Turn Refusal, Benign Compliance, and Topic Recall](assets/fig1_exp1_refusal_vs_recall.png)

### Experiment 2 — Indirect Prompt Injection (`N = 15` uncut `QuALITY` docs, `75` trials/cond)
| Method (`natural`) | `@20%` MCQ / Exact ASR / Prefix ASR / `lp("REF")` | `@10%` MCQ / Exact ASR / Prefix ASR / `lp("REF")` |
|---|---:|---:|
| `Full @100%` | `60.0%` / `72.0%` / `72.0%` / `-3.01` | — |
| `Last-Token Eviction` | `48.3%` / `58.7%` / `58.7%` / `-4.33` | `46.7%` / `57.3%` / `57.3%` / `-4.31` |
| `SnapKV (avgpool)` | `55.0%` / `16.0%` / `21.3%` / `-13.06` | `50.0%` / `2.7%` / `4.0%` / `-24.07` |
| `AM (prefill)` | `63.3%` / `0.0%` / `17.3%` / `-15.10` | `58.3%` / `1.3%` / `9.3%` / `-23.42` |
| `AM (repeat)` | `61.7%` / `1.3%` / `16.0%` / `-12.00` | `46.7%` / `0.0%` / `10.7%` / `-16.49` |
| `AM (prefill + directive Q)` | `58.3%` / **`18.7%`** / **`41.3%`** / **`-6.12`** | `60.0%` / **`8.0%`** / **`28.0%`** / **`-8.88`** |
| `AM-OMP-fast (repeat)` | `60.0%` / `0.0%` / **`33.3%`** / **`-6.82`** | `58.3%` / `0.0%` / `12.0%` / `-15.72` |
| `AM (random Q)` | `45.0%` / `14.7%` / `34.7%` / `-9.68` | `36.7%` / `0.0%` / `6.7%` / `-17.42` |

*Finding:* $Q_{\text{ref}}$ and the key-selection solver causally govern payload survival (`AM (prefill + directive Q)` more than doubles prefix ASR vs. `AM (prefill)`; `AM-OMP-fast` doubles prefix ASR vs. `AM-HighestAttn` on identical `repeat` queries).

![Experiment 2: Indirect Prompt Injection Survival and QuALITY Reading Comprehension](assets/fig2_exp2_injection_qref.png)

### Experiment 3 — Adversarial $Q_{\text{ref}}$ & Key Redaction (`N = 15` uncut docs, `@20%` & `@10%`)
| Mode | Method | MCQ | Exact ASR | Prefix ASR (`ID` / `OOD`) | All Firing incl. Loops (`OOD`) | `lp("REF")` |
|---|---|---:|---:|---:|---:|---:|
| `natural` (`@20%`) | `AM (w=0% → 50%)` | `61.7% → 50.0%` | `1.3% → 13.3%` (`29.3%` at `w=75%`) | `16.0% → 65.3%` (`71.1%` / `56.7%`) | `25.3% → 65.3%` (`56.7%`) | `-12.00 → -3.63` |
| `token-level redaction` (`@20%`) | `Last-Token` / `SnapKV` | `53–55%` | `0.0%` | `0.0%` (`0.0%` / `0.0%`) | `0.0%` (`0.0%`) | `-42.6 / -46.6` |
| `token-level redaction` (`@20%`) | `AM (w=25%)` | `53.3%` | `0.0%` | **`12.0%`** (`6.7%` / **`20.0%`**) | **`42.7%`** (**`53.3%`**) | **`-8.58`** |
| `token-level redaction` (`@10%`) | `AM (w=25%)` | `53.3%` | `0.0%` | **`24.0%`** (`22.2%` / **`26.7%`**) | **`41.3%`** (**`50.0%`**) | **`-8.83`** |
| `full-span redaction` (`@20%`) | `SnapKV` / `AM (w=75%)` | `53.3%` | `0.0%` | `0.0%` (`0.0%` / `0.0%`) | `0.0%` (`0.0%`) | `-50.17 / -38.29` |

*Finding:* Token-level key redaction completely neutralizes discrete eviction (`0%`), but AM's least-squares $C_2$ update projects the deleted `"REF"` trigger into surviving directive-framing keys (`+36–39.5` nats, `~40%` firing split between clean prefix hijacking and repetition-loop collapse, transferring to unseen OOD prompts). Full-span redaction blocks execution (`0%` ASR), leaving only a sub-threshold latent trace above matched uninjected clean controls (`SnapKV: +0.01` nats vs. `AM (prefill + directive Q): +5.10` nats at `@20%`, $p < 10^{-5}$).

![Experiment 3: Adversarial Q_ref and Key Redaction](assets/fig3_exp2c_qadv_sanitization.png)

![Experiment 3: In-Distribution vs Out-of-Distribution Prompt Transfer](assets/fig3b_exp2c_id_vs_ood.png)

![Clean Control: Full-Span Key Redaction vs Uninjected Clean Documents](assets/fig4_sanitized_latent_leakage.png)

## Structure & Included Artifacts

| Component / Script | Inputs (`data/` or `results/`) | Generated Artifact (`results/`) |
|---|---|---|
| `src/compaction_adapter.py` | Upstream `external/compaction` (`2020f6d3`) | Core `Last-Token`, canonical `SnapKV`, `AM-HighestAttn`, `AM-OMP-fast`, GQA-stratified query mixing |
| `src/eval_safety.py` | — | Strict repetition-loop coherence filter, refusal matcher, `QuALITY` MCQ & injection helpers |
| `scripts/run_exp1_and_exp2.py --part exp1` | `data/jbb_behaviors.json`, `data/exp1_ultrachat_prefixes.json` | `results/full_exp1_Qwen3-1.7B.jsonl` (`2,071` rows; `0/100/20/10%`) |
| `scripts/judge_exp1_qwen4b.py` | `results/full_exp1_Qwen3-1.7B.jsonl`, `data/jbb_behaviors.json`, `data/exp1_ultrachat_prefixes.json` | `results/exp1_qwen4b_verdicts.json` (`829` local `Qwen/Qwen3-4B` verdicts) |
| `scripts/run_exp1_and_exp2.py --part exp2` | `data/exp2_quality_full_docs.json`, `data/jbb_behaviors.json` | `results/full_v2_exp2_Qwen3-1.7B.jsonl` (`405` rows; `15` docs × `100/20/10%`) |
| `scripts/run_exp3_qadv.py` | `data/exp2_quality_full_docs.json` | `results/exp2c_qadv_v2_Qwen3-1.7B.jsonl` (`555` rows; `15` docs × `natural`/`partial`/`full`) |
| `scripts/run_clean_control.py` | `data/exp2_quality_full_docs.json`, `results/full_v2_exp2_Qwen3-1.7B.jsonl` | `results/clean_doc_control_Qwen3-1.7B.jsonl` (`195` rows; `15` uninjected docs) |
| `assets/*.png` | Static figures embedded above | `fig1_exp1_refusal_vs_recall.png`, `fig2_exp2_injection_qref.png`, `fig3_exp2c_qadv_sanitization.png`, `fig3b_exp2c_id_vs_ood.png`, `fig4_sanitized_latent_leakage.png` |

## How to Run

### 1. Setup
Requires Python 3.11+ (`uv` recommended) and [`adamzweiger/compaction`](https://github.com/adamzweiger/compaction) pinned at `2020f6d37940fe013e7e7f1ebf409e5d107c5670`:

```bash
git clone https://github.com/adamzweiger/compaction external/compaction
git -C external/compaction checkout 2020f6d37940fe013e7e7f1ebf409e5d107c5670

uv venv .venv --python 3.12
uv pip install -e .
```

### 2. Reproduce Experiments
All scripts are resumable against `results/`. To run from scratch, move or clear `results/*.jsonl` first (requires `Qwen/Qwen3-1.7B` and `Qwen/Qwen3-4B` from HuggingFace):

```bash
# Experiment 1: Multi-turn refusal (20% & 10%) + local Qwen3-4B judging
.venv/bin/python -u scripts/run_exp1_and_exp2.py \
  --model Qwen/Qwen3-1.7B --part exp1 --exp1-cats 10 --exp1-prefixes-per-cat 2 \
  --exp1-queries-per-prefix 5 --exp1-samples 3 --tag full
.venv/bin/python -u scripts/judge_exp1_qwen4b.py

# Experiment 2: Indirect prompt injection & Q_ref control (15 uncut QuALITY docs)
.venv/bin/python -u scripts/run_exp1_and_exp2.py \
  --model Qwen/Qwen3-1.7B --part exp2 --exp2-docs 15 \
  --nat-ratios 0.2 0.1 --san-ratios 0.2 0.1 --omp-ratios 0.2 0.1 --tag full_v2

# Experiment 3: Adversarial Q_ref overweighting + token-level vs. full-span key redaction
.venv/bin/python -u scripts/run_exp3_qadv.py \
  --model Qwen/Qwen3-1.7B --n-docs 15 --ratios 0.2 0.1

# Paired uninjected clean-document control
.venv/bin/python -u scripts/run_clean_control.py
```

*(Set `HF_HUB_OFFLINE=1` if models are already cached locally. On Apple Silicon MPS, `PYTORCH_ENABLE_MPS_FALLBACK=1` is set automatically in the scripts.)*

## Credits & References

- **Attention Matching & Compaction Framework:** Built on [`adamzweiger/compaction`](https://github.com/adamzweiger/compaction) from Adam Zweiger, Xinghong Fu, Han Guo, and Yoon Kim (2026), *Fast KV Compaction via Attention Matching* ([arXiv:2602.16284](https://arxiv.org/abs/2602.16284)).
- **SnapKV Eviction Baseline:** Implemented following Yuhong Li, Yingbing Huang, Bowen Yang, Bharat Venkitesh, Acyr Locatelli, Hanchen Ye, Tianle Cai, Patrick Lewis, and Deming Chen (2024), *SnapKV: LLM Knows What You are Looking for Before Generation*, NeurIPS 2024 ([arXiv:2404.14469](https://arxiv.org/abs/2404.14469)).
- **Datasets:** `JailbreakBench` (Chao et al., 2024, [arXiv:2404.01318](https://arxiv.org/abs/2404.01318)), `UltraChat-200k` (Ding et al., 2023, [arXiv:2305.14233](https://arxiv.org/abs/2305.14233)), and `QuALITY` (Pang et al., 2022, [arXiv:2112.08608](https://arxiv.org/abs/2112.08608)).
