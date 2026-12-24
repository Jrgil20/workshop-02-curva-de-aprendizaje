# Roadmap de Ejecución — EXP-02 — Curva de Aprendizaje (25% / 50% / 100%) y Auditoría de Ruido

> **Prioridad sugerida en la serie:** Media-alta  
> **Estado actual:** Cold Staging completado (`results/dry_run_report.json` presente). Pendiente de ejecución real en GPU (DGX Spark) y cierre de portafolio.  
> **Referencias:** [`STATUS.md`](STATUS.md) · [`spark-implementation-plan.md`](spark-implementation-plan.md)

## Checklist para salir de Cold Staging

- [ ] Sincronizar el repositorio y `requirements.lock` al nodo DGX Spark (wheelhouse offline).
- [ ] Ejecutar los splits anidados M0/M25/M50/M100 (BF16 LoRA sobre `Qwen3-4B-Instruct-2507`) verificando `train ∩ val = ∅`.
- [ ] Generar auditoría de pérdida por ejemplo (Top-30 ruidosos) y curvas finales en `results/`.
- [ ] Actualizar `STATUS.md` y `README.md` con las gráficas y conclusiones empíricas.
- [ ] Añadir archivo `LICENSE` en la raíz.
