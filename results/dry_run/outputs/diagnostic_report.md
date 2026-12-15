# EXP-02 — Diagnostic Report (Nested Learning Curve 25/50/100 + Loss Noise Audit)

> **DRY-RUN (CPU tiny random model fixture)**: mechanical/plumbing validation only; these numbers are NOT experimental evidence about Qwen3-4B or the dataset.

- Generated: `2026-12-15T15:06:58.650319+00:00`
- Seed: `42`
- Configured model: `tiny-qwen3-dryrun-local`
- Model refs used: `{'m25': '/tmp/opencode/exp02-tiny/tiny_qwen3', 'm50': '/tmp/opencode/exp02-tiny/tiny_qwen3', 'm100': '/tmp/opencode/exp02-tiny/tiny_qwen3'}`
- Hardware: `CPU (x86_64)`
- Git commit: `aa5376c33451760df6a531dd228540f0dbc04e72`; clean=`False`
- Task metric: `exact_match (strict JSON schema + canonical field equality)`
- Checkpoint selection metric: `val_task_metric` (assertion passed=True)

## 1. Consolidated Performance Table

| Corte | Época Mejor Ckpt | Eval Loss | Métrica train_probe | Métrica val_set | Brecha Gen. (Train - Val) | Métrica Canario | Tiempo / VRAM Pico |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **M0** (m0) | N/A | 6.4042 | 0.00% | 0.00% | +0.00 pp | 0.00% | 0 min / 0.00 GB (baseline inference only) |
| **M25** (m25) | 0.50 (step 1) | 6.3982 | 0.00% | 0.00% | +0.00 pp | 0.00% | 0.09 min / 0.00 GiB CUDA, 0.55 GiB RSS |
| **M50** (m50) | 0.67 (step 2) | 6.3935 | 0.00% | 0.00% | +0.00 pp | 0.00% | 0.11 min / 0.00 GiB CUDA, 0.54 GiB RSS |
| **M100** (m100) | 0.50 (step 3) | 6.3883 | 0.00% | 0.00% | +0.00 pp | 0.00% | 0.47 min / 0.00 GiB CUDA, 0.54 GiB RSS |

- **Slope_100-50 (val_set):** `+0.00` pp (threshold for data-scaling viability: `>= +3.0` pp).
- **Δ_gen per model (pp):** `{'M0': 0.0, 'M25': 0.0, 'M50': 0.0, 'M100': 0.0}`.
- **Canary relative drop M0→M100:** `None%` (forgetting flag threshold: `> 20%`).

## 2. Hypothesis & Acceptance Checks

| Hypothesis | Check | Observed | Status |
| --- | --- | --- | --- |
| H1 Pipeline & Masking Sanity | sanity_64 overfit acc>=95% & loss<0.05 (floor 90%/0.10) | sanity verdict=NOT_RUN | NOT_RUN |
| H2 eval_loss vs Task Metric Decoupling | checkpoint chosen by val_task_metric, not argmin eval_loss | selection assertion passed=True; best step vs argmin eval_loss step: m25: 1 vs 2, m50: 2 vs 3, m100: 3 vs 6 | PASS |
| H3 Nested Scaling Regime | Δ_gen + slope_100_50 | slope=+0.00 pp; diagnosis=Límite de Capacidad (Alto Sesgo) | INFO |
| H4 Catastrophic Forgetting | canary relative drop <=20% and 0 repetition loops | drop=None%; loops M0/M25/M50/M100=1/0/1/1 | PASS |
| H5 Per-Example Loss Tie-Breaker | prompt tokens masked -100; audit assistant-only | masking_all_100=True; top30 noise overlap=10.0% | PASS |

## 3. EXP-02 Diagnostic Matrix Classification

- **Primary diagnosis:** **Límite de Capacidad (Alto Sesgo)**
- **Matched scenarios:** Límite de Capacidad (Alto Sesgo), Contradicciones Internas
- **Inputs:** `{"train_probe_m100": 0.0, "val_m25": 0.0, "val_m50": 0.0, "val_m100": 0.0, "slope_100_50_pp": 0.0, "delta_gen_m25_pp": 0.0, "delta_gen_m100_pp": 0.0, "val_gain_m25_to_m100_pp": 0.0, "canary_m0": 0.0, "canary_m100": 0.0, "canary_relative_drop": null}`

| Scenario | train_probe | val_set | Δ_gen | Slope_100-50 | Rule outcome |
| --- | --- | --- | --- | --- | --- |
| Falta de Datos (Alta Varianza) | Alto y estable (~90-98%) | Ascenso continuo | Se reduce | >= +3 pp | no |
| Límite de Capacidad (Alto Sesgo) | Bajo/moderado estancado | Bajo y estancado | Estrecha | < +1 pp | MATCH |
| Ruido de Etiquetas / Muestreo | Elevado 88-96% | Plano desde M25/M50 | Persistente y amplia | Plana/nula | no |
| Contradicciones Internas | Meseta <85% | Bajo y oscilante | Variable | Nula/errática | MATCH |
| Olvido Catastrófico | Ascenso consistente | Ascenso consistente | Normal | Positiva | no |

## 4. Top-30 Per-Example Loss Audit & Forensic Tie-Breaker

- Rows audited: `36` (D100 train + val_set).
- Loss normalization: sum token CE over assistant targets / assistant target token count.
- Prompt masking verified on `36` examples: all_prompt_minus_100=`True`.
- Top-30 mean normalized loss: `6.4035`; overall mean: `6.3994`.
- Ground-truth controlled-noise overlap in Top-30: `3/30` (10.0%).
- Automated tie-breaker hint: **Model/LoRA Capacity or other bottleneck (top-30 anomalous fraction < 25%) — inspect hard cases before scaling**.
- Forensic assertions note: metadata `noise_injected` is known only because the dataset is synthetic; the human audit must still classify the 30 rows independently from the table.

### Forensic audit questions (human, 5-minute review of `top30_high_loss.md`)

1. ¿Qué proporción exacta de ejemplos en el Top 30 de pérdida exhibe fallas humanas de anotación o ambigüedades conceptuales?
2. La pendiente observada entre M50 y M100 en validación, ¿supera +3 pp para justificar más datos?
3. ¿El desempeño canario muestra degradación que exija replay o regularización?
4. Decisión final de ingeniería: continuar recolección de datos / sanitizar anotaciones / escalar modelo o rango LoRA.

## 5. Experimental Invalidation Checklist

- Muestreo no anidado: N/A (dry-run fixture)
- Contaminación por duplicación cercana: N/A (dry-run fixture)
- Criterio de parada por eval_loss: PASS (selection strictly by val_task_metric)
- Inestabilidad del conjunto de validación (val_set >= 300): N/A (dry-run fixture)
- Cálculo de pérdida sin enmascaramiento: PASS (prompt labels == -100 verified)
- Gate 1 top-3-word assistant prefix <= 10%: N/A (dry-run fixture)

## 6. Artifacts

- Training histories: `/home/jr_g/Develop/IA_Aplicada/experiments/lab-ia-local-slms-spark/exp-02-curva-de-aprendizaje-25-50-100-y-auditoria-de-ruido/results/dry_run/outputs/evals/train_m{25,50,100}_history.json`
- Eval predictions: `/home/jr_g/Develop/IA_Aplicada/experiments/lab-ia-local-slms-spark/exp-02-curva-de-aprendizaje-25-50-100-y-auditoria-de-ruido/results/dry_run/outputs/evals/m{0,25,50,100}_{val_set,train_probe,canary}.jsonl`
- Best checkpoints: `/tmp/opencode/exp02-tiny/checkpoints/m{25,50,100}_best`
- Loss audit: `/home/jr_g/Develop/IA_Aplicada/experiments/lab-ia-local-slms-spark/exp-02-curva-de-aprendizaje-25-50-100-y-auditoria-de-ruido/results/dry_run/outputs/top30_high_loss.md`, `/home/jr_g/Develop/IA_Aplicada/experiments/lab-ia-local-slms-spark/exp-02-curva-de-aprendizaje-25-50-100-y-auditoria-de-ruido/results/dry_run/outputs/per_example_loss.jsonl`
- Failures: `/home/jr_g/Develop/IA_Aplicada/experiments/lab-ia-local-slms-spark/exp-02-curva-de-aprendizaje-25-50-100-y-auditoria-de-ruido/results/dry_run/outputs/failures_10.md`
- Canary comparison: `/home/jr_g/Develop/IA_Aplicada/experiments/lab-ia-local-slms-spark/exp-02-curva-de-aprendizaje-25-50-100-y-auditoria-de-ruido/results/dry_run/outputs/evals/canary_comparison.md`
- Metrics JSON: `/home/jr_g/Develop/IA_Aplicada/experiments/lab-ia-local-slms-spark/exp-02-curva-de-aprendizaje-25-50-100-y-auditoria-de-ruido/results/dry_run/outputs/metrics.json`
- Learning curve: `/home/jr_g/Develop/IA_Aplicada/experiments/lab-ia-local-slms-spark/exp-02-curva-de-aprendizaje-25-50-100-y-auditoria-de-ruido/results/dry_run/outputs/learning_curve.png`
