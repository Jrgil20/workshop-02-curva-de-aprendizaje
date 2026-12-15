# STATUS — EXP-02 (`workshop-02-curva-de-aprendizaje`)

Fecha: 2026-12-15. Estado: **pausado en Cold Staging; NO ejecutado en DGX Spark; sin dry-run final.**

## Objetivo
Curva de aprendizaje anidada M0/M25/M50/M100 (400/800/1600 train, 400 val) con BF16 LoRA sobre Qwen3-4B-Instruct-2507 y auditoría de ruido por pérdida asistente-enmascarada (`labels=-100`).

## Contenido preservado en este repo
- `README.md`, `spark-implementation-plan.md`, `config.yaml`
- `src/common.py`, `src/00_generate_corpus.py`, `src/01_prepare_splits.py`
- `data/schema.json`, `data/raw/corpus.jsonl` (~2.9 MB, >=2,400 filas con ruido controlado 10%), `data/raw/canary_set.jsonl`
- Pendientes: scripts 02–06, splits `val_set/d25/d50/d100/train_probe/sanity_64` + `split_manifest.json`, auditoría Gate 1 / no-fuga, dry-run con modelo diminuto, `requirements.lock` (no existe aún).

## Decisiones pre-aprobadas
- Dataset estructurado JSON/clasificación >=2,400 filas; si el ruido natural es mínimo, inyectar 10% controlado.
- Checkpoint por `val_task_metric`, nunca por `eval_loss`; evaluación greedy `temp=0` batched.

## Hallazgos del entorno (Spark)
- Cache HF de `Qwen/Qwen3-4B-Instruct-2507` solo tiene tokenizer/config; pesos BF16 completos en `/home/ucab-spark1/models/qwen3-4b-instruct`.
- `Qwen/Qwen2.5-Coder-1.5B-Instruct` está completo en cache HF.
- Spark sin Internet; wheelhouse offline incluye transformers 4.57.6, peft 0.22.0, accelerate 1.16.0, datasets 5.0.1, tokenizers 0.22.2.
- Puerto opcional: `127.0.0.1:8102`.

## Próximos pasos
1. Completar scripts 02–06 y generar splits anidados con asserts de inclusión estricta y `train ∩ val = ∅`.
2. Dry-run CPU con `Qwen3Config` diminuto (masking `-100`, eval greedy, auditoría Top-30, reporte).
3. Fijar `requirements.lock` y correr en Spark.

## Actualización (cierre Cold Staging)

Cold Staging completado: scripts, datasets auditados, `requirements.lock` y `results/dry_run_report.json` presentes. Dry-run CPU/mock ejecutado; NO hubo ejecución real en Spark. Próximo paso: Hot Burst en `dgx-spark` cuando se retome.
