# EXP-02 Implementation Plan — Learning Curve (25% / 50% / 100%) & Per-Example Loss Noise Audit on `dgx-spark`

Technical execution specification for **EXP-02** calibrated to the live `dgx-spark` (`spark-0fbc`, NVIDIA GB10 unified memory) snapshot recorded on `2026-12-15`.

---

## 1. Summary & Feasibility Verdict

| Dimension | Value |
| :--- | :--- |
| **Experiment ID** | `EXP-02` — Nested Learning Curve (`M0`, `M25`, `M50`, `M100`) + Masked Per-Example Loss Audit |
| **Feasibility Verdict** | **FEASIBLE (HIGH MARGIN)** — fits in a single ~2 h Spark session with peak memory `~16 GiB` (`<= 60 GiB` ceiling) |
| **Measured Memory Budget** | `67 GiB` available (`121 GiB` total minus `~53 GiB` used by active shared tenant); safe ceiling `<= 60 GiB` |
| **Primary Model** | `Qwen/Qwen3-4B-Instruct-2507` (already cached in `~/.cache/huggingface/hub/`, BF16 weights `~8.0 GiB`) |
| **Fallback / Dry-Run Model** | `Qwen/Qwen2.5-Coder-1.5B-Instruct` (already cached in `~/.cache/huggingface/hub/`, BF16 weights `~3.0 GiB`) |
| **Training Regime** | Native PyTorch + PEFT **BF16 LoRA** (`r=16`, `alpha=32`, all-linear, gradient checkpointing ON) — no Docker, no `bitsandbytes` dependency required |
| **Estimated Peak Memory** | `~15–16 GiB` unified RAM (training `M100` with `micro_batch=4`, `seq_len=1024`) — `~44 GiB` headroom under `60 GiB` cap |
| **Estimated Spark Wall Time** | `~60–85 min` (nominal) / `~95–115 min` (with shared-tenant GPU contention) — fits in 1 burst session |
| **Assigned Local Port** | `127.0.0.1:8102` (only if optional post-training `llama-server` smoke check is run; off-limits ports `8080/8084/8085/8086/8090` are never touched) |

---

## 2. Scale Adjustments vs. Spec

| Parameter | Original EXP-02 Spec | Adjusted for `dgx-spark` | Rationale |
| :--- | :--- | :--- | :--- |
| **Base Model** | Generic 3B–9B SLM | **`Qwen/Qwen3-4B-Instruct-2507`** (fallback: `Qwen/Qwen2.5-Coder-1.5B-Instruct`) | Already cached on disk (`0 min` download); sits squarely in 3B–9B target band; fits comfortably in BF16 within `<= 60 GiB`. |
| **Precision / Adapter Mode** | QLoRA 4-bit or FP16/BF16 LoRA | **BF16 LoRA** (`torch.bfloat16` base + LoRA `r=16, alpha=32`) | GB10 natively accelerates BF16; avoids `bitsandbytes` `aarch64` / CUDA 13.0 wheel fragility while staying at `~16 GiB` peak unified RAM. |
| **Dataset Volume ($D_{100}$)** | Unspecified (Master Guide: 500–2,000 for strict JSON/classification) | **Raw `>= 2,400` -> Deduped `2,000` total**: `val_set=400`, $D_{100}=1{,}600$, $D_{50}=800$, $D_{25}=400$, `train_probe=200` ($\subset D_{25}$) | Satisfies `val_set >= 300` (exact `400` from delegation spec), ensures `train_probe=200` is a strict subset of $D_{25}$, and keeps 3 nested runs inside a 2 h burst. |
| **Canary Set Size** | 30–50 general prompts | **40 prompts** (15 reasoning, 15 instruction-following, 10 common-sense/negation) | Exact midpoint of spec; fast batched evaluation (`< 20 s` per model). |
| **Eval Cadence During Training** | Every `0.25` to `0.5` epochs (delegation text: `0.25`) | **Every `0.5` epochs** (`8` evals per split, `24` total) with **batched greedy decoding** (`eval_batch_size=32`, left-padding) | Valid under Paso 4.3 (`0.25–0.5`). Cuts eval time from `~33 min` to `~16 min` across 3 splits while preserving full `eval_loss` vs. task-metric trajectory; switch to `0.25` only if contention is low and single eval `< 30 s`. |
| **Max Sequence / Generation Length** | Unspecified | `max_seq_len=1024` (train), `max_new_tokens=192` (greedy eval) | Prevents activation/KV spikes under shared `60 GiB` ceiling; appropriate for structured JSON/classification tasks. |
| **LoRA Guardrail Alignment** | `r=16, alpha=32` (`alpha/r = 2.0`), 4–5 epochs, stop by task metric | Keep `r=16, alpha=32` (`alpha/r = 2.0 <= 2.0` Gate 3 pass), **4 epochs**, log `eval_loss` every `0.5` epoch but **select checkpoint strictly by `val_set` task metric** | Honors EXP-02's core hypothesis (proving `eval_loss` can rise while task metric improves) while obeying Gate 3's `alpha/r <= 2.0` and `lr=2e-4` limits. |
| **Containerization** | Implicitly agnostic | **Native `python3 -m venv`** under `~/lab-ia-local/exp-02/.venv` | Docker is unavailable (`permission denied` on `/var/run/docker.sock`); `~/lora_venv` belongs to another tenant and must not be touched. |

---

## 3. Environment Setup

| Component | Configuration |
| :--- | :--- |
| **Workspace Root** | `~/lab-ia-local/exp-02/` |
| **Virtualenv** | `/usr/bin/python3 -m venv ~/lab-ia-local/exp-02/.venv` (Python `3.12.3`, isolated from system Python and tenant `~/lora_venv`) |
| **CUDA Path** | `export PATH=/usr/local/cuda-13.0/bin:$PATH` and `export LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}` |
| **PyTorch (`aarch64` / GB10)** | Install CUDA 12.8+ / 13.0 `aarch64` wheel from PyTorch CUDA index (`--index-url https://download.pytorch.org/whl/cu128` or `cu130` if published); verify `torch.cuda.is_available() == True` and `torch.cuda.get_device_capability()` before training |
| **Core ML Packages** | `transformers>=4.51,<5.0` (Qwen3 support), `peft>=0.15`, `accelerate>=1.5`, `datasets>=3.4`, `safetensors`, `datasketch` (MinHash LSH), `scikit-learn` (F1/stratified split), `jsonschema`, `matplotlib`, `psutil` |
| **Lockfile** | Generate `~/lab-ia-local/exp-02/requirements.lock` via `pip freeze --exclude-editable > requirements.lock` immediately after verification |
| **Deterministic Seeds** | `SEED=42` enforced across `random`, `numpy`, `torch.manual_seed`, `torch.cuda.manual_seed_all`, `transformers.set_seed(42)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `TOKENIZERS_PARALLELISM=false` |
| **HF Offline Cache Mode** | `HF_HUB_OFFLINE=1` during Spark burst runs once cached model availability is verified in `~/.cache/huggingface/hub/` |

---

## 4. Directory Layout & Scripts

All experiment artifacts live strictly inside `~/lab-ia-local/exp-02/`:

```text
~/lab-ia-local/exp-02/
├── .venv/                         # Isolated Python 3.12 venv (never touch ~/lora_venv)
├── requirements.lock              # Pinned pip freeze output
├── config.yaml                    # Single source of truth for model, seeds, LoRA, batch, eval cadence
├── data/
│   ├── raw/corpus.jsonl           # Input task corpus (staged from laptop)
│   ├── raw/canary_set.jsonl       # 40 fixed general-capability canary prompts
│   └── splits/
│       ├── val_set.jsonl          # 400 stratified, frozen validation examples
│       ├── train_probe.jsonl      # 200 fixed examples drawn strictly from D25
│       ├── d25.jsonl              # 400 training examples (strict subset of D50)
│       ├── d50.jsonl              # 800 training examples (D25 + 400 disjoint)
│       ├── d100.jsonl             # 1,600 training examples (D50 + 800 disjoint)
│       ├── sanity_64.jsonl        # 64 verified clean examples from D25
│       └── split_manifest.json    # SHA-256 hashes, dedup counts, set-inclusion assert log
├── scripts/
│   ├── 01_prepare_splits.py       # SHA-256 + MinHash LSH (J>=0.85) dedup, Gate 1 entropy audit, nested split + assert checks
│   ├── 02_eval_model.py           # Deterministic greedy eval (temp=0, batched) on val_set, train_probe, canary_set
│   ├── 03_sanity_overfit.py       # 64-example 25-epoch overfit gate (dropout=0, wd=0) with diagnostic abort report
│   ├── 04_train_curve.py          # Trains M25/M50/M100 (4 epochs, eval every 0.5 ep), saves best ckpt by task metric
│   ├── 05_audit_per_example_loss.py # M100 eval-mode forward pass with -100 prompt mask -> top30_high_loss.md
│   └── 06_analyze_and_plot.py     # Computes Δ_gen, Slope_100_50, diagnostic classification, curves & 10 real failures
└── outputs/
    ├── checkpoints/               # Best adapter checkpoints only (m25_best/, m50_best/, m100_best/)
    ├── evals/                     # Per-model JSONL predictions & per-checkpoint eval logs
    ├── metrics.json               # Consolidated delegation contract telemetry
    ├── top30_high_loss.md         # Forensic Top-30 table (Index, Norm Loss, Prompt, Expected, M100 Pred)
    ├── failures_10.md             # 10 uncensored real failure cases from M100 on val_set
    ├── learning_curve.png         # Task metric & eval_loss vs. split size / epoch
    └── diagnostic_report.md       # Final EXP-02 Diagnostic Matrix & human audit template
```

---

## 5. Run Matrix

All runs use `Qwen/Qwen3-4B-Instruct-2507` (BF16), `seed=42`, `max_seq_len=1024`, LoRA all-linear (`q,k,v,o,gate,up,down`), `r=16`, `alpha=32`, `micro_batch=4`, `grad_accum=4` (effective batch = `16`), cosine LR `2e-4`, `warmup_ratio=0.05`, gradient checkpointing ON, `adamw_torch_fused`.

| Run ID | Script | Dataset / Scope | Epochs / Steps | Eval / Decode Config | Est. Peak Unified Mem | Est. Wall Time (Nominal / Contended) | Output Artifact |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **R0-PREP** | `01_prepare_splits.py` | Raw `>=2,400` -> `2,000` deduped | N/A (CPU) | SHA-256 + MinHash (`J>=0.85`) + Gate 1 entropy (`<=10%`) | `~1.5 GiB` | `1 min` / `2 min` (run offline on laptop) | `data/splits/*.jsonl`, `split_manifest.json` |
| **R1-M0** | `02_eval_model.py` | `M0` base on `val_set` (400) + `train_probe` (200) + `canary` (40) | Inference only | Greedy (`temp=0`, `top_p=1.0`, no rep penalty, `bs=32`) | `~10.5 GiB` | `2 min` / `4 min` | `outputs/evals/m0_*.jsonl` |
| **R2-SANITY** | `03_sanity_overfit.py` | `sanity_64` (64 clean $\subset D_{25}$) | 25 epochs / `100` steps | `dropout=0`, `wd=0`, final greedy eval on `sanity_64` | `~14.5 GiB` | `3 min` / `5 min` | `outputs/evals/sanity_report.json` (ABORT gate) |
| **R3-M25** | `04_train_curve.py` | $D_{25}$ (400) | 4 epochs / `100` steps | `val_set` greedy eval + `eval_loss` every `0.5` ep (`8` evals) | `~15.5 GiB` | `10 min` / `16 min` | `checkpoints/m25_best/` |
| **R4-M50** | `04_train_curve.py` | $D_{50}$ (800) | 4 epochs / `200` steps | `val_set` greedy eval + `eval_loss` every `0.5` ep (`8` evals) | `~15.5 GiB` | `14 min` / `22 min` | `checkpoints/m50_best/` |
| **R5-M100** | `04_train_curve.py` | $D_{100}$ (1,600) | 4 epochs / `400` steps | `val_set` greedy eval + `eval_loss` every `0.5` ep (`8` evals) | `~16.0 GiB` | `22 min` / `35 min` | `checkpoints/m100_best/` |
| **R6-XEVAL** | `02_eval_model.py` | Best `M25`, `M50`, `M100` on `train_probe` + `val_set` + `canary` | Inference only | Greedy (`temp=0`, `bs=32`) | `~11.0 GiB` | `6 min` / `10 min` | `outputs/evals/m{25,50,100}_final.jsonl` |
| **R7-AUDIT** | `05_audit_per_example_loss.py` | Best `M100` forward pass on $D_{100} \cup \text{val\_set}$ (`2,000` rows) + greedy pred on Top-30 | Inference (`no_grad`) | Assistant-only masked loss (`labels=-100` on prompt), normalized by target token count | `~11.5 GiB` | `4 min` / `7 min` | `outputs/top30_high_loss.md` |
| **R8-REPORT** | `06_analyze_and_plot.py` | All `outputs/evals/*` | N/A (CPU) | Computes $\Delta_{gen}$, $\text{Slope}_{100-50}$, plots, 10 failures | `~0.5 GiB` | `1 min` (offline on laptop) | `metrics.json`, `failures_10.md`, `diagnostic_report.md` |

**Total Spark GPU Burst (R1–R7):** Peak `<= 16.0 GiB` (`<= 60 GiB` ceiling), Wall Time `~57 min` nominal / `~99 min` contended (fits inside a single 2 h session).

---

## 6. Execution Order (Cold Staging, Hot Burst)

### Phase A — Cold Staging (Offline Laptop, CPU Only, ~30–45 min)
1. Author scripts `01`–`06` and `config.yaml` locally; unit-test `01_prepare_splits.py` and prompt-masking logic (`labels == -100` on every non-assistant token) on a 10-row mock fixture.
2. Run `01_prepare_splits.py` on the raw dataset to generate `val_set` (400), `d25` (400), `d50` (800), `d100` (1,600), `train_probe` (200), `sanity_64` (64), and `split_manifest.json`.
3. Enforce Gate 1 (`qlora-fine-tuning-guardrails`): verify top 3-word assistant prefix repetition `<= 10.0%` and confirm zero leakage (`assert len(set(val) & set(d100)) == 0`, `assert d25 < d50 < d100`, `assert train_probe <= d25`).
4. Prepare `canary_set.jsonl` (40 fixed prompts with deterministic scoring rubrics) and verify exact `Qwen3-4B-Instruct-2507` chat template token boundaries (`<|im_start|>assistant\n` ... `<|im_end|>`).
5. Stage `scripts/`, `config.yaml`, and `data/splits/` for transfer to `~/lab-ia-local/exp-02/` on `dgx-spark`.

### Phase B — Hot Burst on `dgx-spark` (Single ~90–115 min Session)
1. **Pre-flight check (5 min):** Verify `free -h` (`>= 25 GiB` available), `nvidia-smi` (confirm active tenant footprint; never interfere), create `~/lab-ia-local/exp-02/.venv`, install pinned deps, export `requirements.lock`, and confirm cached `Qwen/Qwen3-4B-Instruct-2507`.
2. **R1-M0 Baseline (2–4 min):** Run `02_eval_model.py --model base` on `val_set`, `train_probe`, and `canary_set`.
3. **R2-SANITY Gate (3–5 min):** Run `03_sanity_overfit.py` on `sanity_64`. **Hard stop if `acc < 95%` or `loss >= 0.05`** (inspect chat template, `-100` masking, `enable_thinking=False`, or LR before burning GPU time).
4. **R3-M25 -> R4-M50 -> R5-M100 (46–73 min):** Run `04_train_curve.py` sequentially (`--split d25`, then `d50`, then `d100`). Free CUDA cache between runs (`torch.cuda.empty_cache()` / fresh Python process per split so unified memory resets cleanly).
5. **R6-XEVAL (6–10 min):** Run `02_eval_model.py` across best checkpoints (`m25_best`, `m50_best`, `m100_best`) on `train_probe`, `val_set`, and `canary_set`.
6. **R7-AUDIT (4–7 min):** Run `05_audit_per_example_loss.py` with `m100_best` to generate `top30_high_loss.md` and full per-example loss CSV/JSON.
7. **Session-Split Fallback:** If shared-tenant contention pushes wall time beyond 2 h, cleanly split after **R4-M50** (Session 1: `R1 + R2 + R3 + R4` ~45 min; Session 2: `R5 + R6 + R7` ~50 min).

### Phase C — Post-Lab Offline Analysis (Laptop, CPU Only, ~30 min)
1. Pull `outputs/` (`metrics.json`, `evals/`, `top30_high_loss.md`, `requirements.lock`) back to the laptop (do not pull large safetensors checkpoints unless archiving).
2. Run `06_analyze_and_plot.py` to generate `learning_curve.png`, `failures_10.md`, and `diagnostic_report.md`.
3. Perform the **5-Minute Human Forensic Audit** on `top30_high_loss.md` (classify each of the 30 rows as `Label/Schema Noise` vs. `Legitimate Hard Case`) and record the final engineering decision (More Data vs. Data Sanitization vs. Scale Capacity).

---

## 7. Telemetry & Artifacts (Delegation Contract)

Every item below is mandatory for the experiment to be accepted as valid evidence under the Master Guide Delegation Contract:

| Required Artifact | File Path | Mandatory Contents / Schema |
| :--- | :--- | :--- |
| **Structured Telemetry** | `outputs/metrics.json` | `git_commit`, `seed` (`42`), `model_id`, `hardware` (`GB10`), per-split time series (`epoch`, `step`, `train_loss`, `eval_loss`, `val_task_metric`), best-checkpoint summary (`M0`, `M25`, `M50`, `M100`), `delta_gen`, `slope_100_50`, `canary_score`, `peak_cuda_allocated_gib`, `peak_rss_gib`, `wall_time_sec` |
| **Peak Memory Telemetry** | Inside `metrics.json` + `outputs/memory_log.jsonl` | Sampled via `torch.cuda.max_memory_allocated()`, `torch.cuda.max_memory_reserved()`, and `psutil.Process().memory_info().rss` (critical on GB10 unified memory where RSS + CUDA share the same pool) |
| **10 Uncensored Real Failures** | `outputs/failures_10.md` | Exactly **10 real failure cases** from `M100` on `val_set`: `example_id`, full prompt, ground-truth output, raw `M100` greedy prediction, failure mode tag (`schema_error`, `wrong_label`, `hallucination`, `truncation`) |
| **Canary Evaluation Log** | `outputs/evals/canary_comparison.md` | Side-by-side `M0` vs. `M25` vs. `M50` vs. `M100` scores and raw outputs on the 40-prompt canary set + repetition-loop check |
| **Top-30 Loss Audit Table** | `outputs/top30_high_loss.md` | Ranked table (`1..30`) with `Index`, `Split` (`train`/`val`), `Assistant_Tokens`, `Normalized_Loss`, `Prompt`, `Expected_Output`, `M100_Predicted_Output` |
| **Environment Pin** | `requirements.lock` | Exact `pip freeze` from `~/lab-ia-local/exp-02/.venv` |
| **Split Provenance** | `data/splits/split_manifest.json` | Exact counts, SHA-256 hashes of every split file, MinHash dedup drop count, Gate 1 prefix repetition %, and programmatic assertion results |
| **Repo Commit Hash** | Recorded in `metrics.json` and `diagnostic_report.md` | `git rev-parse HEAD` + `git status --short` cleanliness flag |

---

## 8. Acceptance Checks Mapped to Hypotheses

### Hypothesis Validation Matrix

| Hypothesis | Metric / Test | Pass / Classification Threshold | Failure / Abort Action |
| :--- | :--- | :--- | :--- |
| **H1: Pipeline & Masking Sanity** | `R2-SANITY` on 64 clean examples (25 ep, `dropout=0`, `wd=0`) | **Pass:** `sanity_acc >= 95%` AND `train_loss < 0.05` (hard delegation floor: `acc >= 90%`, `loss < 0.10`) | **ABORT pipeline immediately.** Emit diagnostic report inspecting chat template tokens, `-100` prompt masking, `enable_thinking=False`, and LR scale. |
| **H2: `eval_loss` vs. Task Metric Decoupling** | Checkpoint trajectory across `0.5..4.0` epochs on `val_set` | Best checkpoint chosen by `val_task_metric` (`temp=0`) is logged alongside `argmin(eval_loss)`; confirm whether `eval_loss` rises while `val_task_metric` plateaus/improves | If checkpoint was selected by `argmin(eval_loss)`, mark run **INVALID** and re-select from saved eval metrics. |
| **H3: Nested Scaling Regime Diagnosis** | $\Delta_{gen} = \text{Metric}(\text{train\_probe}) - \text{Metric}(\text{val\_set})$ and $\text{Slope}_{100-50} = \text{Metric}(\text{val}, M_{100}) - \text{Metric}(\text{val}, M_{50})$ | **High Variance (Data):** `train_probe ~90–98%`, shrinking $\Delta_{gen}$, $\text{Slope}_{100-50} \ge +3.0$ pp.<br>**High Bias (Capacity):** low/flat train & val, narrow $\Delta_{gen}$, $\text{Slope}_{100-50} < +1.0$ pp.<br>**Label Noise:** high train (`88–96%`), flat val, wide persistent $\Delta_{gen}$.<br>**Contradictions:** `train_probe < 85%` plateau, oscillating val. | Unclassified / noisy curve -> inspect `split_manifest.json` and `top30_high_loss.md` before drawing conclusions. |
| **H4: Catastrophic Forgetting Bound** | Relative drop on 40-prompt `canary_set`: $(S_{M0} - S_{Mk}) / S_{M0}$ | **Pass:** drop `<= 20%` (target `<= 10%`) and `0` infinite-repetition loops | Flag **Catastrophic Forgetting**; recommend lower LR (`1e-4`), `alpha=16`, or 10–20% general instruction replay. |
| **H5: Per-Example Loss Tie-Breaker** | Human forensic audit of `top30_high_loss.md` (assistant-only masked loss from `M100`) | **`> 25–30%` anomalous/broken labels** -> Bottleneck is **Dataset Noise** (sanitize/relabel).<br>**`100%` valid hard edge cases** -> Bottleneck is **Model/LoRA Capacity** (scale to 8B–9B or $r \ge 64$). | If prompt tokens were included in loss calculation, mark audit **INVALID** and re-run `05_audit_per_example_loss.py`. |

### Programmatic Invalidation Checklist (5 Hard Gates from EXP-02)
1. `assert set(d25_ids) < set(d50_ids) < set(d100_ids)` — strict nesting; failure = **INVALID**.
2. `assert max_jaccard(d100, val_set) < 0.85` and `assert len(set(d100_ids) & set(val_ids)) == 0` — zero near-duplicate leakage; failure = **INVALID**.
3. `assert checkpoint_selection_metric == "val_task_metric"` (never `eval_loss`); failure = **INVALID**.
4. `assert len(val_set) >= 300` (configured at `400`); failure = **INVALID**.
5. `assert (labels[prompt_mask] == -100).all()` verified by unit test on both training collator and `05_audit_per_example_loss.py`; failure = **INVALID**.

---

## 9. Risks & Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| **Shared-Tenant Unified Memory OOM** | Active tenant already holds `~47.2 GiB` (`67 GiB` available, `0 GiB` swap); an OOM kills our process or destabilizes the host | Cap peak footprint at `~16 GiB` (BF16 4B + gradient checkpointing + `micro_batch=4` + `max_seq_len=1024`). Run `M25/M50/M100` in separate Python subprocesses so OS reclaims unified memory cleanly. Check `free -h` before each run. |
| **Shared-Tenant GPU Contention (96% Util)** | Wall-clock time stretches 1.5x–2x, risking overrun of 2 h session | Use batched greedy evaluation (`eval_batch_size=32`), `0.5`-epoch eval cadence, and pre-defined Session-Split boundary after `R4-M50`. |
| **Loss Masking Bug (Prompt Tokens Included)** | Silently invalidates both training perplexity and `top30_high_loss.md` | Implement explicit `DataCollatorForCompletionOnlyLM` (or custom token-offset masking using `<|im_start|>assistant\n`), plus a mandatory assertion printing decoded unmasked tokens on sample `0` before training starts. |
| **Qwen3 Chat Template / Thinking Tag Drift** | `Qwen3` tokenizers can emit `<think>...</think>` blocks if `enable_thinking` is not explicitly set, breaking greedy JSON Exact Match and Sanity Overfit | Pass `enable_thinking=False` (where supported by tokenizer) consistently across training, eval, and audit; verify exact special tokens in `R2-SANITY`. |
| **Synthetic Dataset Mode Collapse (Guardrails G1/G2)** | Low-entropy dataset causes artificial `train_probe` inflation and repetitive loops | Enforce Gate 1 (`top 3-word prefix <= 10%`) in `01_prepare_splits.py`. If task is single-turn structured extraction/classification, document explicit Gate 2 single-turn exemption while enforcing output diversity and hard-negative/abstention cases. |
| **Unbatched Greedy Eval Bottleneck** | Evaluating 400 `val_set` rows at `bs=1` takes ~25–30 min *per checkpoint* (>10 h total) | Mandate left-padded batched generation (`eval_batch_size=32`, `use_cache=True`, `max_new_tokens=192`) with `pad_token_id` verified distinct from `eos_token_id` (or explicit `attention_mask`). |
| **Cluster Safety Violation** | Interfering with other tenants' jobs, ports, or `~/lora_venv` | Never run `sudo`, `kill`, `pkill`, `fuser -k`. Never touch `~/lora_venv`. Never bind ports `8080/8084/8085/8086/8090`; if optional `llama-server` QA is run, bind only `127.0.0.1:8102` with `-np 1 -c 16384`. |

---

## 10. Commands Cheat-Sheet

All commands below assume an interactive shell on `dgx-spark` (after staging `scripts/`, `config.yaml`, and `data/splits/` into `~/lab-ia-local/exp-02/`). No `sudo`, `kill`, `pkill`, `fuser -k`, or Docker is used.

### 10.1 Pre-Flight & Isolated Environment Setup
```bash
# Check available unified memory (>= 25 GiB free/available required) and GPU status
free -h
nvidia-smi

# Create isolated workspace & Python 3.12 virtualenv (never touch ~/lora_venv)
mkdir -p ~/lab-ia-local/exp-02/{data/raw,data/splits,scripts,outputs/checkpoints,outputs/evals}
cd ~/lab-ia-local/exp-02
/usr/bin/python3 -m venv .venv
source .venv/bin/activate

# Configure CUDA 13.0 toolchain path
export PATH="/usr/local/cuda-13.0/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}"

# Install PyTorch (CUDA aarch64) + pinned ML stack
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install "transformers>=4.51,<5.0" "peft>=0.15" "accelerate>=1.5" \
            "datasets>=3.4" safetensors datasketch scikit-learn jsonschema matplotlib psutil

# Verify CUDA + GB10 visibility and lock dependencies
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
pip freeze --exclude-editable > requirements.lock
```

### 10.2 Execution Sequence (Deterministic, Offline HF Cache)
```bash
cd ~/lab-ia-local/exp-02
source .venv/bin/activate
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# R0: Split preparation & assertions (normally run offline on laptop; re-verify on Spark if needed)
python scripts/01_prepare_splits.py --config config.yaml

# R1: Baseline M0 evaluation (val_set + train_probe + canary_set)
python scripts/02_eval_model.py --config config.yaml --tag m0 --adapter none

# R2: Sanity Overfit Test (64 clean examples, 25 epochs, dropout=0, wd=0) — HARD ABORT GATE
python scripts/03_sanity_overfit.py --config config.yaml

# R3–R5: Nested learning curve (separate processes to release unified memory cleanly)
python scripts/04_train_curve.py --config config.yaml --split d25  --tag m25
python scripts/04_train_curve.py --config config.yaml --split d50  --tag m50
python scripts/04_train_curve.py --config config.yaml --split d100 --tag m100

# R6: Cross-evaluation of best checkpoints on train_probe, val_set, and canary_set
python scripts/02_eval_model.py --config config.yaml --tag m25  --adapter outputs/checkpoints/m25_best
python scripts/02_eval_model.py --config config.yaml --tag m50  --adapter outputs/checkpoints/m50_best
python scripts/02_eval_model.py --config config.yaml --tag m100 --adapter outputs/checkpoints/m100_best

# R7: Masked per-example loss audit on M100 -> outputs/top30_high_loss.md
python scripts/05_audit_per_example_loss.py --config config.yaml --adapter outputs/checkpoints/m100_best

# R8: Consolidate metrics.json, failures_10.md, learning_curve.png, diagnostic_report.md
python scripts/06_analyze_and_plot.py --config config.yaml
```

### 10.3 Optional: Post-Training `llama-server` Smoke Check (Only if Exporting Merged GGUF)
```bash
# Strictly bound to 127.0.0.1 on EXP-02 assigned port 8102 (Gate 4: -np 1, -c 16384)
# Run in foreground and stop cleanly with Ctrl+C when finished.
~/llama.cpp/build/bin/llama-server \
  -m ~/lab-ia-local/exp-02/outputs/m100-merged-q8_0.gguf \
  --host 127.0.0.1 \
  --port 8102 \
  -ngl 99 \
  -c 16384 \
  -np 1 \
  --temp 0.0
```
