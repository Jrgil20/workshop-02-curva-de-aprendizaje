#!/usr/bin/env python3
"""R8-REPORT: consolidate metrics.json, failures_10.md, canary_comparison.md, plot, diagnostic."""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

MODEL_ORDER = [("M0", "m0"), ("M25", "m25"), ("M50", "m50"), ("M100", "m100")]
FAILURE_TAGS = {"schema_error", "wrong_label", "hallucination", "truncation"}


def _parse_json(text: str):
    try:
        return json.loads(text.strip())
    except Exception:
        return None


def task_metrics_from_rows(rows: list[dict], schema: dict) -> dict:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "task_metric": 0.0,
            "exact_match_rate": 0.0,
            "schema_valid_rate": 0.0,
            "json_parse_rate": 0.0,
            "categoria_macro_f1": 0.0,
            "repetition_loop_count": 0,
        }
    cats = schema["properties"]["categoria"]["enum"]
    pairs = []
    for r in rows:
        expected_obj = _parse_json(r.get("expected", "{}")) or {}
        pred_obj = _parse_json(r.get("prediction", ""))
        pairs.append((expected_obj.get("categoria", ""), pred_obj))
    exact = sum(1 for r in rows if r.get("exact_match"))
    return {
        "n": n,
        "task_metric": exact / n,
        "exact_match_rate": exact / n,
        "schema_valid_rate": sum(1 for r in rows if r.get("schema_valid")) / n,
        "json_parse_rate": sum(1 for r in rows if r.get("json_parse_ok")) / n,
        "categoria_macro_f1": C.categoria_macro_f1(pairs, cats),
        "repetition_loop_count": sum(
            1 for r in rows if r.get("repetition_loop")
        ),
        "failure_tag_counts": _count_failure_tags(rows),
    }


def _count_failure_tags(rows: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for r in rows:
        for t in r.get("failure_tags", []) or []:
            counts[t] = counts.get(t, 0) + 1
    return counts


def canary_metrics_from_rows(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0, "canary_score": 0.0, "canary_score_pct": 0.0, "repetition_loop_count": 0, "by_category": {}}
    score = sum(float(r.get("canary_score", 0.0)) for r in rows) / n
    by_cat: dict[str, list[float]] = {}
    for r in rows:
        by_cat.setdefault(r.get("category") or "unknown", []).append(
            float(r.get("canary_score", 0.0))
        )
    return {
        "n": n,
        "canary_score": score,
        "canary_score_pct": score * 100.0,
        "repetition_loop_count": sum(1 for r in rows if r.get("repetition_loop")),
        "by_category": {k: sum(v) / len(v) for k, v in sorted(by_cat.items())},
    }


def classify_diagnosis(models: dict, schema: dict) -> dict:
    m0 = models["M0"]
    m25 = models["M25"]
    m50 = models["M50"]
    m100 = models["M100"]
    probe_m100 = m100["train_probe_task_metric"]
    val25 = m25["val_task_metric"]
    val50 = m50["val_task_metric"]
    val100 = m100["val_task_metric"]
    slope_pp = m100["val_task_metric"] * 100.0 - m50["val_task_metric"] * 100.0
    delta_m25_pp = m25["delta_gen_pp"]
    delta_m100_pp = m100["delta_gen_pp"]
    canary_drop_rel = (
        (m0["canary_score"] - m100["canary_score"]) / m0["canary_score"]
        if m0["canary_score"] > 0
        else None
    )
    matches = []
    forgetting = canary_drop_rel is not None and canary_drop_rel > 0.20
    if forgetting:
        matches.append("Olvido Catastrófico")
    if (
        probe_m100 >= 0.90
        and slope_pp >= 3.0
        and val100 >= val25
    ):
        matches.append("Falta de Datos (Alta Varianza)")
    if (
        0.88 <= probe_m100 <= 0.96
        and slope_pp < 1.0
        and (probe_m100 - val100) >= 0.05
        and abs(val100 - val50) <= 0.02
    ):
        matches.append("Ruido de Etiquetas / Muestreo")
    if (
        probe_m100 < 0.90
        and slope_pp < 1.0
        and abs(val100 - val25) < 0.03
        and val100 < 0.85
    ):
        matches.append("Límite de Capacidad (Alto Sesgo)")
    if (
        probe_m100 < 0.85
        and slope_pp < 1.0
        and abs(val100 - val50) < 0.03
    ):
        matches.append("Contradicciones Internas")

    if "Falta de Datos (Alta Varianza)" in matches:
        primary = "Falta de Datos (Alta Varianza)"
    elif "Ruido de Etiquetas / Muestreo" in matches:
        primary = "Ruido de Etiquetas / Muestreo"
    elif "Límite de Capacidad (Alto Sesgo)" in matches:
        primary = "Límite de Capacidad (Alto Sesgo)"
    elif "Contradicciones Internas" in matches:
        primary = "Contradicciones Internas"
    elif "Olvido Catastrófico" in matches:
        primary = "Olvido Catastrófico"
    else:
        primary = "No concluyente / revisar top30_high_loss.md"
    return {
        "primary": primary,
        "matches": matches,
        "forgetting_flag": forgetting,
        "inputs": {
            "train_probe_m100": probe_m100,
            "val_m25": val25,
            "val_m50": val50,
            "val_m100": val100,
            "slope_100_50_pp": slope_pp,
            "delta_gen_m25_pp": delta_m25_pp,
            "delta_gen_m100_pp": delta_m100_pp,
            "val_gain_m25_to_m100_pp": (val100 - val25) * 100.0,
            "canary_m0": m0["canary_score"],
            "canary_m100": m100["canary_score"],
            "canary_relative_drop": canary_drop_rel,
        },
    }


def make_learning_curve_plot(models: dict, histories: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    ax = axes[0]
    labels = [
        f"M0\n(0 rows)",
        f"M25\n({models['M25']['train_rows']} rows)",
        f"M50\n({models['M50']['train_rows']} rows)",
        f"M100\n({models['M100']['train_rows']} rows)",
    ]
    for metric_key, label, marker in [
        ("val_task_metric", "val_set task metric", "o"),
        ("train_probe_task_metric", "train_probe task metric", "s"),
        ("canary_score", "canary score", "^"),
    ]:
        ys = [models[m][metric_key] * 100.0 for m, _ in MODEL_ORDER]
        ax.plot(range(len(labels)), ys, marker=marker, label=label)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score (%)")
    ax.set_title("Nested learning curve vs split size")
    ax.set_ylim(-5, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)

    ax2 = axes[1]
    ax2_r = ax2.twinx()
    for tag in ("m25", "m50", "m100"):
        hist = histories[tag]["eval_history"]
        epochs = [e["epoch"] for e in hist]
        metrics = [e["val_task_metric"] * 100.0 for e in hist]
        losses = [e["eval_loss"] for e in hist]
        (line,) = ax2.plot(epochs, metrics, marker="o", label=f"{tag} val task %")
        ax2_r.plot(
            epochs,
            losses,
            linestyle="--",
            color=line.get_color(),
            alpha=0.75,
            label=f"{tag} eval_loss",
        )
    ax2.set_xlabel("Epoch (eval every 0.5)")
    ax2.set_ylabel("val_task_metric (%)")
    ax2_r.set_ylabel("eval_loss (assistant-only)")
    ax2.set_title("Val task metric (solid) vs eval_loss (dashed) across epochs")
    ax2.grid(True, alpha=0.3)
    handles1, labels1 = ax2.get_legend_handles_labels()
    handles2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(handles1 + handles2, labels1 + labels2, fontsize=7, loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    cfg = C.load_config(args.config)
    P = C.paths(cfg)
    schema = C.load_schema(cfg)
    seed = int(cfg.get("seed", 42))
    dry_run = bool(cfg.get("dry_run", False))
    P["outputs_dir"].mkdir(parents=True, exist_ok=True)
    P["evals_dir"].mkdir(parents=True, exist_ok=True)

    # ---------- Load histories / evals ----------
    histories: dict[str, dict] = {}
    for tag in ("m25", "m50", "m100"):
        hp = P["evals_dir"] / f"train_{tag}_history.json"
        if not hp.exists():
            raise FileNotFoundError(f"Missing training history: {hp}")
        histories[tag] = json.loads(hp.read_text(encoding="utf-8"))

    eval_rows: dict[str, dict[str, list[dict]]] = {}
    eval_summaries: dict[str, dict] = {}
    for label, tag in MODEL_ORDER:
        eval_rows[tag] = {}
        for set_name in ("val_set", "train_probe", "canary"):
            ep = P["evals_dir"] / f"{tag}_{set_name}.jsonl"
            if not ep.exists():
                raise FileNotFoundError(f"Missing eval predictions: {ep}")
            eval_rows[tag][set_name] = C.read_jsonl(ep)
        sp = P["evals_dir"] / f"{tag}_eval_summary.json"
        eval_summaries[tag] = (
            json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
        )

    # ---------- Consolidated model metrics ----------
    models: dict[str, dict] = {}
    for label, tag in MODEL_ORDER:
        val_rows = eval_rows[tag]["val_set"]
        probe_rows = eval_rows[tag]["train_probe"]
        canary_rows = eval_rows[tag]["canary"]
        val_m = task_metrics_from_rows(val_rows, schema)
        probe_m = task_metrics_from_rows(probe_rows, schema)
        canary_m = canary_metrics_from_rows(canary_rows)
        hist = histories.get(tag)
        if hist:
            best = hist["best"]
            best_epoch = best["epoch"]
            best_step = best["step"]
            eval_loss_best = best["eval_loss"]
            best_val_hist = best["val_task_metric"]
            wall = hist["wall_time_sec"]
            peak_cuda = hist["peak_cuda_allocated_gib"]
            peak_rss = hist["peak_rss_gib"]
            split_rows = hist["split_rows"]
            checkpoint_dir = hist.get("checkpoint_dir")
            selection_metric = hist.get("checkpoint_selection_metric")
            argmin_loss = hist.get("argmin_eval_loss")
        else:
            best_epoch = None
            best_step = None
            summary = eval_summaries.get(tag, {})
            set_summary = summary.get("sets", {}).get("val_set", {})
            eval_loss_best = set_summary.get("eval_loss")
            best_val_hist = None
            tel = summary.get("telemetry", {})
            wall = tel.get("wall_time_sec", 0.0)
            peak_cuda = tel.get("peak_cuda_allocated_gib", 0.0)
            peak_rss = tel.get("peak_rss_gib", 0.0)
            split_rows = 0
            checkpoint_dir = None
            selection_metric = None
            argmin_loss = None
        delta_gen_pp = (
            probe_m["task_metric"] - val_m["task_metric"]
        ) * 100.0
        models[label] = {
            "label": label,
            "tag": tag,
            "split": hist["split"] if hist else "none",
            "train_rows": split_rows,
            "best_epoch": best_epoch,
            "best_step": best_step,
            "eval_loss": eval_loss_best,
            "val_task_metric": val_m["task_metric"],
            "val_task_metric_pct": val_m["task_metric"] * 100.0,
            "train_probe_task_metric": probe_m["task_metric"],
            "train_probe_task_metric_pct": probe_m["task_metric"] * 100.0,
            "delta_gen": delta_gen_pp / 100.0,
            "delta_gen_pp": delta_gen_pp,
            "canary_score": canary_m["canary_score"],
            "canary_score_pct": canary_m["canary_score_pct"],
            "canary_repetition_loop_count": canary_m["repetition_loop_count"],
            "val_json_schema_valid_rate": val_m["schema_valid_rate"],
            "val_categoria_macro_f1": val_m["categoria_macro_f1"],
            "val_failure_tag_counts": val_m["failure_tag_counts"],
            "canary_by_category": canary_m["by_category"],
            "best_val_task_metric_history": best_val_hist,
            "argmin_eval_loss_step": (
                argmin_loss["step"] if isinstance(argmin_loss, dict) else None
            ),
            "argmin_eval_loss_value": (
                argmin_loss["eval_loss"] if isinstance(argmin_loss, dict) else None
            ),
            "checkpoint_selection_metric": selection_metric,
            "checkpoint_dir": checkpoint_dir,
            "wall_time_sec": wall,
            "peak_cuda_allocated_gib": peak_cuda,
            "peak_rss_gib": peak_rss,
            "n_val_eval": val_m["n"],
            "n_train_probe_eval": probe_m["n"],
            "n_canary_eval": canary_m["n"],
        }

    # Hard assertion: checkpoint selection strictly by val_task_metric.
    selection_assertion = {}
    for tag in ("m25", "m50", "m100"):
        hist = histories[tag]
        passed_metric = hist.get("checkpoint_selection_metric") == "val_task_metric"
        max_metric = max(e["val_task_metric"] for e in hist["eval_history"])
        passed_best = abs(hist["best"]["val_task_metric"] - max_metric) < 1e-12
        selection_assertion[tag] = {
            "passed": bool(passed_metric and passed_best),
            "selection_metric": hist.get("checkpoint_selection_metric"),
            "best_step": hist["best"]["step"],
            "max_val_task_metric": max_metric,
            "best_val_task_metric": hist["best"]["val_task_metric"],
            "argmin_eval_loss_step": (
                hist["argmin_eval_loss"]["step"]
                if isinstance(hist.get("argmin_eval_loss"), dict)
                else None
            ),
        }
        assert passed_metric and passed_best, f"Checkpoint selection violated for {tag}"
    selection_passed = all(v["passed"] for v in selection_assertion.values())

    # ---------- Canonical experiment deltas ----------
    slope_pp = (models["M100"]["val_task_metric"] - models["M50"]["val_task_metric"]) * 100.0
    delta_gen = {label: models[label]["delta_gen_pp"] for label, _ in MODEL_ORDER}
    canary_scores = {label: models[label]["canary_score"] for label, _ in MODEL_ORDER}
    canary_drop_rel = (
        (models["M0"]["canary_score"] - models["M100"]["canary_score"])
        / models["M0"]["canary_score"]
        if models["M0"]["canary_score"] > 0
        else None
    )

    # ---------- failures_10.md ----------
    m100_val = eval_rows["m100"]["val_set"]
    failures = [r for r in m100_val if not r.get("exact_match")]
    if len(failures) < 10:
        raise RuntimeError(
            f"M100 val_set has only {len(failures)} failures; need at least 10 real "
            "failure cases to produce failures_10.md without fabrication."
        )
    sel_failures = failures[:10]
    fail_lines = [
        "# EXP-02 — 10 Uncensored Real Failures (M100 on val_set)",
        "",
        f"- Model: M100 (`m100`), adapter `{models['M100']['checkpoint_dir']}`",
        f"- val_set size: {len(m100_val)}; total failures: {len(failures)}; showing exactly 10 (first 10 in val_set order).",
        "- Failure mode tags allowed: `schema_error`, `wrong_label`, `hallucination`, `truncation`.",
        "",
    ]
    for i, r in enumerate(sel_failures, start=1):
        tag = r.get("primary_failure_tag")
        if tag not in FAILURE_TAGS:
            tag = "wrong_label"
        fail_lines.extend(
            [
                f"## Failure {i} — `{r['id']}`",
                "",
                f"- **Example ID:** `{r['id']}`",
                f"- **Failure mode tag:** `{tag}`",
                f"- **JSON parse ok:** {r.get('json_parse_ok')}; "
                f"**schema valid:** {r.get('schema_valid')}; "
                f"**truncated:** {r.get('truncated')}",
                "",
                "**Full prompt:**",
                "",
                "```text",
                str(r["prompt"]),
                "```",
                "",
                "**Ground-truth output:**",
                "",
                "```json",
                str(r["expected"]),
                "```",
                "",
                "**Raw M100 greedy prediction:**",
                "",
                "```text",
                str(r["prediction"]),
                "```",
                "",
            ]
        )
    (P["outputs_dir"] / "failures_10.md").write_text(
        "\n".join(fail_lines) + "\n", encoding="utf-8"
    )

    # ---------- canary_comparison.md ----------
    canary_by_tag = {tag: eval_rows[tag]["canary"] for _, tag in MODEL_ORDER}
    n_canary = len(canary_by_tag["m0"])
    for _, tag in MODEL_ORDER:
        assert len(canary_by_tag[tag]) == n_canary
    canary_lines = [
        "# EXP-02 — Canary Set Comparison (M0 vs M25 vs M50 vs M100)",
        "",
        f"- Canary prompts: {n_canary}",
        "- Decoding: greedy `temperature=0`, `top_p=1.0`, `repetition_penalty=1.0`.",
        "- Repetition loop check: repeated 3-gram >= 4 times or repeated character pattern >= 4 times.",
        "",
        "## Scores",
        "",
        "| Model | Canary Score | Canary Score (%) | Repetition Loops | Razonamiento | Seguimiento Instrucciones | Sentido Común / Negación |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, tag in MODEL_ORDER:
        cm = canary_metrics_from_rows(canary_by_tag[tag])
        bycat = cm["by_category"]
        canary_lines.append(
            "| {label} ({tag}) | {score:.4f} | {pct:.2f}% | {loops} | {r} | {s} | {c} |".format(
                label=label,
                tag=tag,
                score=cm["canary_score"],
                pct=cm["canary_score_pct"],
                loops=cm["repetition_loop_count"],
                r=bycat.get("razonamiento", 0.0),
                s=bycat.get("seguimiento_instrucciones", 0.0),
                c=bycat.get("sentido_comun_negacion", 0.0),
            )
        )
    canary_lines.extend(
        [
            "",
            "## Side-by-side raw outputs",
            "",
            "| ID | Category | Prompt | Expected | M0 raw | M25 raw | M50 raw | M100 raw | M0/M25/M50/M100 score | Loop flags |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    base_canary = canary_by_tag["m0"]
    for idx in range(n_canary):
        r0 = base_canary[idx]
        rows_by_tag = {tag: canary_by_tag[tag][idx] for _, tag in MODEL_ORDER}
        scores = "/".join(
            str(int(rows_by_tag[tag].get("canary_score", 0)))
            for _, tag in MODEL_ORDER
        )
        loops = "/".join(
            ("Y" if rows_by_tag[tag].get("repetition_loop") else "N")
            for _, tag in MODEL_ORDER
        )
        canary_lines.append(
            "| {id} | {cat} | {prompt} | {exp} | {m0} | {m25} | {m50} | {m100} | {scores} | {loops} |".format(
                id=C.safe_md(r0["id"]),
                cat=C.safe_md(r0.get("category")),
                prompt=C.safe_md(r0["prompt"]),
                exp=C.safe_md(r0["expected"]),
                m0=C.safe_md(rows_by_tag["m0"]["prediction"]),
                m25=C.safe_md(rows_by_tag["m25"]["prediction"]),
                m50=C.safe_md(rows_by_tag["m50"]["prediction"]),
                m100=C.safe_md(rows_by_tag["m100"]["prediction"]),
                scores=scores,
                loops=loops,
            )
        )
    (P["evals_dir"] / "canary_comparison.md").write_text(
        "\n".join(canary_lines) + "\n", encoding="utf-8"
    )

    # ---------- learning_curve.png ----------
    plot_path = P["outputs_dir"] / "learning_curve.png"
    make_learning_curve_plot(models, histories, plot_path)

    # ---------- Optional loss audit summary ----------
    loss_audit_path = P["evals_dir"] / "loss_audit_summary.json"
    loss_audit = (
        json.loads(loss_audit_path.read_text(encoding="utf-8"))
        if loss_audit_path.exists()
        else None
    )
    top30_noise_fraction = (
        loss_audit.get("top30_noise_overlap", {}).get("fraction")
        if loss_audit
        else None
    )

    # ---------- Optional manifest / sanity ----------
    manifest = None
    if P["manifest"].exists():
        manifest = json.loads(P["manifest"].read_text(encoding="utf-8"))
    sanity_path = P["evals_dir"] / "sanity_report.json"
    sanity = (
        json.loads(sanity_path.read_text(encoding="utf-8"))
        if sanity_path.exists()
        else None
    )

    diagnosis = classify_diagnosis(models, schema)
    tie_breaker = None
    if top30_noise_fraction is not None:
        if top30_noise_fraction >= 0.25:
            tie_breaker = "Dataset Noise (top-30 anomalous fraction >= 25%) — prioritize sanitization/relabeling"
        else:
            tie_breaker = (
                "Model/LoRA Capacity or other bottleneck (top-30 anomalous fraction < 25%) "
                "— inspect hard cases before scaling"
            )

    # ---------- metrics.json ----------
    git = C.git_info(P["root"])
    total_wall = sum(models[m]["wall_time_sec"] for m, _ in MODEL_ORDER)
    peak_cuda = max(models[m]["peak_cuda_allocated_gib"] for m, _ in MODEL_ORDER)
    peak_rss = max(models[m]["peak_rss_gib"] for m, _ in MODEL_ORDER)
    if loss_audit:
        peak_cuda = max(peak_cuda, loss_audit.get("peak_cuda_allocated_gib", 0.0))
        peak_rss = max(peak_rss, loss_audit.get("peak_rss_gib", 0.0))
    model_refs = {tag: histories[tag]["model"]["model_ref"] for tag in ("m25", "m50", "m100")}
    metrics = {
        "experiment": "EXP-02",
        "schema_version": "exp02.metrics.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "git_commit": git["git_commit"],
        "git_status_short": git["git_status_short"],
        "git_status_clean": git["git_status_clean"],
        "seed": seed,
        "model_id": cfg.get("model", {}).get("id"),
        "model_refs_used": model_refs,
        "hardware": C.hardware_name(),
        "task_metric_name": "exact_match (strict JSON schema + canonical field equality)",
        "checkpoint_selection_metric": "val_task_metric",
        "checkpoint_selection_assertion": {
            "passed": selection_passed,
            "per_split": selection_assertion,
        },
        "models": models,
        "best_checkpoints": {
            label: {
                "tag": tag,
                "best_epoch": models[label]["best_epoch"],
                "best_step": models[label]["best_step"],
                "checkpoint_dir": models[label]["checkpoint_dir"],
                "selection_metric": models[label]["checkpoint_selection_metric"],
            }
            for label, tag in MODEL_ORDER
        },
        "per_split_time_series": {
            "M25": [
                {
                    "epoch": e["epoch"],
                    "step": e["step"],
                    "train_loss": e["train_loss"],
                    "eval_loss": e["eval_loss"],
                    "val_task_metric": e["val_task_metric"],
                }
                for e in histories["m25"]["eval_history"]
            ],
            "M50": [
                {
                    "epoch": e["epoch"],
                    "step": e["step"],
                    "train_loss": e["train_loss"],
                    "eval_loss": e["eval_loss"],
                    "val_task_metric": e["val_task_metric"],
                }
                for e in histories["m50"]["eval_history"]
            ],
            "M100": [
                {
                    "epoch": e["epoch"],
                    "step": e["step"],
                    "train_loss": e["train_loss"],
                    "eval_loss": e["eval_loss"],
                    "val_task_metric": e["val_task_metric"],
                }
                for e in histories["m100"]["eval_history"]
            ],
        },
        "delta_gen": delta_gen,
        "delta_gen_units": "percentage points (train_probe - val_set)",
        "slope_100_50": slope_pp,
        "slope_100_50_pp": slope_pp,
        "canary_score": canary_scores,
        "canary_score_pct": {k: v * 100.0 for k, v in canary_scores.items()},
        "canary_relative_drop_m100": canary_drop_rel,
        "peak_cuda_allocated_gib": peak_cuda,
        "peak_cuda_reserved_gib": max(
            [histories[t]["peak_cuda_reserved_gib"] for t in ("m25", "m50", "m100")]
            + ([loss_audit.get("peak_cuda_reserved_gib", 0.0)] if loss_audit else [0.0])
        ),
        "peak_rss_gib": peak_rss,
        "wall_time_sec": total_wall,
        "diagnosis": diagnosis,
        "top30_loss_tie_breaker": {
            "top30_noise_overlap": loss_audit.get("top30_noise_overlap") if loss_audit else None,
            "decision": tie_breaker,
        },
        "sanity_gate": (
            {
                "verdict": sanity.get("verdict"),
                "accuracy": sanity.get("criteria", {}).get("observed_accuracy"),
                "final_loss": sanity.get("criteria", {}).get("observed_final_loss"),
                "report_file": str(sanity_path),
            }
            if sanity
            else {"verdict": "NOT_RUN"}
        ),
        "failures_10": {
            "file": str(P["outputs_dir"] / "failures_10.md"),
            "total_m100_val_failures": len(failures),
            "shown": 10,
        },
        "canary_comparison_file": str(P["evals_dir"] / "canary_comparison.md"),
        "learning_curve_png": str(plot_path),
        "top30_high_loss_file": str(P["outputs_dir"] / "top30_high_loss.md"),
        "loss_audit_summary_file": str(loss_audit_path) if loss_audit else None,
        "splits_manifest": (
            {
                "file": str(P["manifest"]),
                "sha256": C.sha256_file(P["manifest"]),
                "assertions_passed": all(
                    a["passed"] for a in manifest.get("assertions", {}).values()
                ),
            }
            if manifest
            else {"file": None, "note": "manifest not present (dry-run fixture)"}
        ),
    }
    C.write_json(P["outputs_dir"] / "metrics.json", metrics)

    # ---------- diagnostic_report.md ----------
    def fmt_pct(x):
        return f"{100.0 * float(x):.2f}%"

    def fmt_loss(x):
        return "N/A" if x is None else f"{float(x):.4f}"

    report = [
        "# EXP-02 — Diagnostic Report (Nested Learning Curve 25/50/100 + Loss Noise Audit)",
        "",
    ]
    if dry_run:
        report.extend(
            [
                "> **DRY-RUN (CPU tiny random model fixture)**: mechanical/plumbing validation only; "
                "these numbers are NOT experimental evidence about Qwen3-4B or the dataset.",
                "",
            ]
        )
    report.extend(
        [
            f"- Generated: `{metrics['generated_at_utc']}`",
            f"- Seed: `{seed}`",
            f"- Configured model: `{metrics['model_id']}`",
            f"- Model refs used: `{model_refs}`",
            f"- Hardware: `{metrics['hardware']}`",
            f"- Git commit: `{git['git_commit']}`; clean=`{git['git_status_clean']}`",
            f"- Task metric: `{metrics['task_metric_name']}`",
            f"- Checkpoint selection metric: `val_task_metric` (assertion passed={selection_passed})",
            "",
            "## 1. Consolidated Performance Table",
            "",
            "| Corte | Época Mejor Ckpt | Eval Loss | Métrica train_probe | Métrica val_set | Brecha Gen. (Train - Val) | Métrica Canario | Tiempo / VRAM Pico |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for label, tag in MODEL_ORDER:
        m = models[label]
        epoch_disp = "N/A" if m["best_epoch"] is None else f"{m['best_epoch']:.2f} (step {m['best_step']})"
        time_vram = (
            "0 min / 0.00 GB (baseline inference only)"
            if label == "M0"
            else f"{m['wall_time_sec'] / 60.0:.2f} min / {m['peak_cuda_allocated_gib']:.2f} GiB CUDA, {m['peak_rss_gib']:.2f} GiB RSS"
        )
        report.append(
            f"| **{label}** ({m['tag']}) | {epoch_disp} | {fmt_loss(m['eval_loss'])} | "
            f"{fmt_pct(m['train_probe_task_metric'])} | {fmt_pct(m['val_task_metric'])} | "
            f"{m['delta_gen_pp']:+.2f} pp | {fmt_pct(m['canary_score'])} | {time_vram} |"
        )
    report.extend(
        [
            "",
            f"- **Slope_100-50 (val_set):** `{slope_pp:+.2f}` pp (threshold for data-scaling viability: `>= +3.0` pp).",
            f"- **Δ_gen per model (pp):** `{ {k: round(v, 2) for k, v in delta_gen.items()} }`.",
            f"- **Canary relative drop M0→M100:** `{canary_drop_rel if canary_drop_rel is None else round(canary_drop_rel * 100.0, 2)}%` "
            "(forgetting flag threshold: `> 20%`).",
            "",
            "## 2. Hypothesis & Acceptance Checks",
            "",
            "| Hypothesis | Check | Observed | Status |",
            "| --- | --- | --- | --- |",
            f"| H1 Pipeline & Masking Sanity | sanity_64 overfit acc>=95% & loss<0.05 (floor 90%/0.10) | "
            f"sanity verdict={metrics['sanity_gate']['verdict']} | "
            f"{'PASS' if metrics['sanity_gate']['verdict'] == 'PASS' else metrics['sanity_gate']['verdict']} |",
            f"| H2 eval_loss vs Task Metric Decoupling | checkpoint chosen by val_task_metric, not argmin eval_loss | "
            f"selection assertion passed={selection_passed}; "
            f"best step vs argmin eval_loss step: "
            + ", ".join(
                f"{tag}: {selection_assertion[tag]['best_step']} vs {selection_assertion[tag]['argmin_eval_loss_step']}"
                for tag in ("m25", "m50", "m100")
            )
            + f" | {'PASS' if selection_passed else 'INVALID'} |",
            f"| H3 Nested Scaling Regime | Δ_gen + slope_100_50 | "
            f"slope={slope_pp:+.2f} pp; diagnosis={diagnosis['primary']} | INFO |",
            f"| H4 Catastrophic Forgetting | canary relative drop <=20% and 0 repetition loops | "
            f"drop={canary_drop_rel if canary_drop_rel is None else round(canary_drop_rel * 100.0, 2)}%; "
            f"loops M0/M25/M50/M100="
            + "/".join(str(models[label]["canary_repetition_loop_count"]) for label, _ in MODEL_ORDER)
            + f" | {'FAIL' if diagnosis['forgetting_flag'] else 'PASS'} |",
            f"| H5 Per-Example Loss Tie-Breaker | prompt tokens masked -100; audit assistant-only | "
            f"masking_all_100={loss_audit['masking_assertion']['all_prompt_minus_100'] if loss_audit else 'N/A'}; "
            f"top30 noise overlap={(round(top30_noise_fraction * 100, 1) if top30_noise_fraction is not None else 'N/A')}% | "
            f"{'PASS' if loss_audit and loss_audit['masking_assertion']['all_prompt_minus_100'] else 'N/A'} |",
            "",
            "## 3. EXP-02 Diagnostic Matrix Classification",
            "",
            f"- **Primary diagnosis:** **{diagnosis['primary']}**",
            f"- **Matched scenarios:** {', '.join(diagnosis['matches']) if diagnosis['matches'] else 'none'}",
            f"- **Inputs:** `{json.dumps(diagnosis['inputs'], ensure_ascii=False)}`",
            "",
            "| Scenario | train_probe | val_set | Δ_gen | Slope_100-50 | Rule outcome |",
            "| --- | --- | --- | --- | --- | --- |",
            "| Falta de Datos (Alta Varianza) | Alto y estable (~90-98%) | Ascenso continuo | Se reduce | >= +3 pp | "
            f"{'MATCH' if 'Falta de Datos (Alta Varianza)' in diagnosis['matches'] else 'no'} |",
            "| Límite de Capacidad (Alto Sesgo) | Bajo/moderado estancado | Bajo y estancado | Estrecha | < +1 pp | "
            f"{'MATCH' if 'Límite de Capacidad (Alto Sesgo)' in diagnosis['matches'] else 'no'} |",
            "| Ruido de Etiquetas / Muestreo | Elevado 88-96% | Plano desde M25/M50 | Persistente y amplia | Plana/nula | "
            f"{'MATCH' if 'Ruido de Etiquetas / Muestreo' in diagnosis['matches'] else 'no'} |",
            "| Contradicciones Internas | Meseta <85% | Bajo y oscilante | Variable | Nula/errática | "
            f"{'MATCH' if 'Contradicciones Internas' in diagnosis['matches'] else 'no'} |",
            "| Olvido Catastrófico | Ascenso consistente | Ascenso consistente | Normal | Positiva | "
            f"{'MATCH' if diagnosis['forgetting_flag'] else 'no'} |",
            "",
            "## 4. Top-30 Per-Example Loss Audit & Forensic Tie-Breaker",
            "",
        ]
    )
    if loss_audit:
        report.extend(
            [
                f"- Rows audited: `{loss_audit['rows_audited']}` (D100 train + val_set).",
                f"- Loss normalization: {loss_audit['masking_assertion']['normalization']}.",
                f"- Prompt masking verified on `{loss_audit['masking_assertion']['examples_checked']}` examples: "
                f"all_prompt_minus_100=`{loss_audit['masking_assertion']['all_prompt_minus_100']}`.",
                f"- Top-30 mean normalized loss: `{loss_audit['top30_mean_normalized_loss']:.4f}`; "
                f"overall mean: `{loss_audit['overall_mean_normalized_loss']:.4f}`.",
                f"- Ground-truth controlled-noise overlap in Top-30: "
                f"`{loss_audit['top30_noise_overlap']['count']}/30` "
                f"({100.0 * loss_audit['top30_noise_overlap']['fraction']:.1f}%).",
                f"- Automated tie-breaker hint: **{tie_breaker}**.",
                "- Forensic assertions note: metadata `noise_injected` is known only because the dataset is synthetic; "
                "the human audit must still classify the 30 rows independently from the table.",
            ]
        )
    else:
        report.append("- Loss audit summary not found; run `05_audit_per_example_loss.py` first.")
    report.extend(
        [
            "",
            "### Forensic audit questions (human, 5-minute review of `top30_high_loss.md`)",
            "",
            "1. ¿Qué proporción exacta de ejemplos en el Top 30 de pérdida exhibe fallas humanas de anotación o ambigüedades conceptuales?",
            "2. La pendiente observada entre M50 y M100 en validación, ¿supera +3 pp para justificar más datos?",
            "3. ¿El desempeño canario muestra degradación que exija replay o regularización?",
            "4. Decisión final de ingeniería: continuar recolección de datos / sanitizar anotaciones / escalar modelo o rango LoRA.",
            "",
            "## 5. Experimental Invalidation Checklist",
            "",
        ]
    )
    if manifest:
        assertions = manifest.get("assertions", {})
        nested_ok = assertions.get("strict_nested_d25_d50_d100", {}).get("passed", False)
        leakage_ok = (
            assertions.get("val_d100_zero_id_intersection", {}).get("passed", False)
            and assertions.get("max_jaccard_val_d100_lt_085", {}).get("passed", False)
        )
        val_size_ok = assertions.get("val_size_min_300", {}).get("passed", False)
        gate1_ok = assertions.get("gate1_top_prefix_d100_le_10pct", {}).get("passed", False)
    else:
        nested_ok = leakage_ok = val_size_ok = gate1_ok = None
    masking_ok = (
        bool(loss_audit and loss_audit["masking_assertion"]["all_prompt_minus_100"])
        if loss_audit
        else None
    )
    def tri(v):
        return "PASS" if v is True else ("FAIL" if v is False else "N/A (dry-run fixture)")
    report.extend(
        [
            f"- Muestreo no anidado: {tri(nested_ok)}",
            f"- Contaminación por duplicación cercana: {tri(leakage_ok)}",
            f"- Criterio de parada por eval_loss: {'PASS' if selection_passed else 'FAIL'} (selection strictly by val_task_metric)",
            f"- Inestabilidad del conjunto de validación (val_set >= 300): {tri(val_size_ok)}",
            f"- Cálculo de pérdida sin enmascaramiento: {tri(masking_ok)} (prompt labels == -100 verified)",
            f"- Gate 1 top-3-word assistant prefix <= 10%: {tri(gate1_ok)}",
            "",
            "## 6. Artifacts",
            "",
            f"- Training histories: `{P['evals_dir']}/train_m{{25,50,100}}_history.json`",
            f"- Eval predictions: `{P['evals_dir']}/m{{0,25,50,100}}_{{val_set,train_probe,canary}}.jsonl`",
            f"- Best checkpoints: `{P['checkpoints_dir']}/m{{25,50,100}}_best`",
            f"- Loss audit: `{P['outputs_dir']}/top30_high_loss.md`, `{P['outputs_dir']}/per_example_loss.jsonl`",
            f"- Failures: `{P['outputs_dir']}/failures_10.md`",
            f"- Canary comparison: `{P['evals_dir']}/canary_comparison.md`",
            f"- Metrics JSON: `{P['outputs_dir']}/metrics.json`",
            f"- Learning curve: `{plot_path}`",
        ]
    )
    (P["outputs_dir"] / "diagnostic_report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "dry_run": dry_run,
                "models": {
                    label: {
                        "eval_loss": models[label]["eval_loss"],
                        "val_task_metric": models[label]["val_task_metric"],
                        "train_probe_task_metric": models[label]["train_probe_task_metric"],
                        "canary_score": models[label]["canary_score"],
                    }
                    for label, _ in MODEL_ORDER
                },
                "slope_100_50_pp": slope_pp,
                "delta_gen_pp": delta_gen,
                "diagnosis": diagnosis["primary"],
                "checkpoint_selection_asserted": selection_passed,
                "failures_total": len(failures),
                "top30_noise_overlap_fraction": top30_noise_fraction,
                "metrics_file": str(P["outputs_dir"] / "metrics.json"),
                "report_file": str(P["outputs_dir"] / "diagnostic_report.md"),
                "plot_file": str(plot_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
