#!/usr/bin/env python3
"""R7-AUDIT: M100 masked assistant-only per-example loss over D100 U val_set -> top30 table."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--adapter",
        required=True,
        help="M100 best adapter path, e.g. outputs/checkpoints/m100_best",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--tag", default="m100")
    args = parser.parse_args()

    cfg = C.load_config(args.config)
    C.configure_offline(cfg)
    C.set_determinism(int(cfg.get("seed", 42)))
    P = C.paths(cfg)
    P["evals_dir"].mkdir(parents=True, exist_ok=True)
    schema = C.load_schema(cfg)
    tr = cfg["training"]
    max_seq_len = int(tr.get("max_seq_len", 1024))
    max_new_tokens = int(tr.get("max_new_tokens", 192))
    eval_batch_size = int(tr.get("eval_batch_size", 32))
    audit_batch_size = int(cfg.get("audit", {}).get("batch_size", 8))

    t0 = time.time()
    model, tokenizer, model_meta = C.load_model_with_adapter(
        cfg, model_override=args.model, adapter_arg=args.adapter
    )
    adapter_path = model_meta.get("adapter_path")
    assert adapter_path is not None, "05_audit_per_example_loss.py requires a trained adapter"

    d100_rows = C.read_jsonl(P["splits_dir"] / "d100.jsonl")
    val_rows = C.read_jsonl(P["splits_dir"] / "val_set.jsonl")
    rows = []
    for r in d100_rows:
        rr = dict(r)
        rr["_split"] = "train"
        rows.append(rr)
    for r in val_rows:
        rr = dict(r)
        rr["_split"] = "val"
        rows.append(rr)
    assert len({r["id"] for r in rows}) == len(rows), "duplicate ids in audit union"
    assert len(rows) >= 30, f"need >=30 rows for top30 table, got {len(rows)}"

    session_mask_check = C.describe_mask_sample(tokenizer, rows[0], cfg, max_seq_len)
    print("MASKING_ASSERTION_SAMPLE0", json.dumps(session_mask_check, ensure_ascii=False))

    per_example = C.per_example_losses(
        model,
        tokenizer,
        rows,
        cfg,
        max_seq_len=max_seq_len,
        batch_size=audit_batch_size,
    )
    all_prompt_masked = all(e["prompt_all_minus_100"] for e in per_example)
    all_have_tokens = all(e["assistant_tokens"] > 0 for e in per_example)
    assert all_prompt_masked, "Prompt tokens were not all masked with -100"
    assert all_have_tokens, "Example with zero assistant tokens"

    ranked = sorted(per_example, key=lambda e: (-e["normalized_loss"], e["id"]))
    top30 = ranked[:30]
    assert len(top30) == 30
    prompts = [e["prompt"] for e in top30]
    generations = C.greedy_generate(
        model,
        tokenizer,
        prompts,
        cfg,
        max_new_tokens=max_new_tokens,
        batch_size=eval_batch_size,
    )
    top30_rows = []
    for rank, (entry, gen) in enumerate(zip(top30, generations), start=1):
        row = {
            "rank": rank,
            "id": entry["id"],
            "index": entry["id"],
            "split": entry["split"],
            "normalized_loss": entry["normalized_loss"],
            "loss_sum": entry["loss_sum"],
            "assistant_tokens": entry["assistant_tokens"],
            "prompt_tokens": entry["prompt_tokens"],
            "prompt": entry["prompt"],
            "expected_output": entry["expected"],
            "m100_predicted_output": gen["prediction"],
            "prediction_truncated": gen["truncated"],
            "meta_noise_injected": entry["meta_noise_injected"],
            "meta_stratum": entry["meta_stratum"],
        }
        top30_rows.append(row)

    for entry in per_example:
        entry["expected_output"] = entry.pop("expected")
    C.write_jsonl(P["outputs_dir"] / "per_example_loss.jsonl", ranked)
    C.write_jsonl(P["outputs_dir"] / "top30_high_loss.jsonl", top30_rows)

    # Markdown table: Rank, Index, Split, Assistant_Tokens, Normalized_Loss,
    # Prompt, Expected_Output, M100_Predicted_Output.
    md_lines = [
        "# EXP-02 Top-30 High-Loss Examples (M100 masked assistant-only loss)",
        "",
        f"- Model ref: `{model_meta['model_ref']}`",
        f"- Adapter: `{adapter_path}`",
        f"- Examples audited: {len(per_example)} (D100 train={len(d100_rows)}, val_set={len(val_rows)})",
        f"- Loss normalization: sum of assistant-token cross-entropy / assistant target tokens "
        f"(prompt tokens strictly `labels=-100`); all_prompt_minus_100={all_prompt_masked}",
        f"- Mask assertion examples verified: {sum(1 for e in per_example if e['prompt_all_minus_100'])}/{len(per_example)}",
        f"- Assistant tokens total: {sum(e['assistant_tokens'] for e in per_example)}",
        "",
        "| Rank | Index | Split | Assistant_Tokens | Normalized_Loss | Prompt | Expected_Output | M100_Predicted_Output |",
        "| --- | --- | --- | ---: | ---: | --- | --- | --- |",
    ]
    for row in top30_rows:
        md_lines.append(
            "| {rank} | {idx} | {split} | {tokens} | {loss:.6f} | {prompt} | {expected} | {pred} |".format(
                rank=row["rank"],
                idx=C.safe_md(row["index"]),
                split=row["split"],
                tokens=row["assistant_tokens"],
                loss=row["normalized_loss"],
                prompt=C.safe_md(row["prompt"]),
                expected=C.safe_md(row["expected_output"]),
                pred=C.safe_md(row["m100_predicted_output"]),
            )
        )
    top30_path = P["outputs_dir"] / "top30_high_loss.md"
    top30_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    wall = time.time() - t0
    mem = C.memory_snapshot()
    C.append_memory_log(
        P["memory_log"],
        {
            "phase": "loss_audit",
            "tag": args.tag,
            "rows": len(per_example),
            "model_ref": model_meta["model_ref"],
            "adapter": adapter_path,
            **mem,
        },
    )
    by_split: dict[str, dict] = {}
    for split_name in ("train", "val"):
        subset = [e for e in per_example if e["split"] == split_name]
        if subset:
            by_split[split_name] = {
                "n": len(subset),
                "mean_normalized_loss": sum(e["normalized_loss"] for e in subset)
                / len(subset),
                "assistant_tokens": sum(e["assistant_tokens"] for e in subset),
            }
    top30_noise = sum(1 for r in top30_rows if r["meta_noise_injected"])
    summary = {
        "experiment": "EXP-02",
        "tag": args.tag,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_meta,
        "adapter_arg": args.adapter,
        "adapter_path": adapter_path,
        "rows_audited": len(per_example),
        "splits": {
            "d100_train": len(d100_rows),
            "val_set": len(val_rows),
        },
        "masking_assertion": {
            "sample0": session_mask_check,
            "examples_checked": len(per_example),
            "all_prompt_minus_100": all_prompt_masked,
            "all_have_assistant_tokens": all_have_tokens,
            "assistant_tokens_total": sum(e["assistant_tokens"] for e in per_example),
            "prompt_tokens_total": sum(e["prompt_tokens"] for e in per_example),
            "normalization": "sum token CE over assistant targets / assistant target token count",
        },
        "overall_mean_normalized_loss": sum(e["normalized_loss"] for e in per_example)
        / len(per_example),
        "loss_by_split": by_split,
        "top30": [
            {
                "rank": r["rank"],
                "index": r["index"],
                "split": r["split"],
                "assistant_tokens": r["assistant_tokens"],
                "normalized_loss": r["normalized_loss"],
                "meta_noise_injected": r["meta_noise_injected"],
            }
            for r in top30_rows
        ],
        "top30_mean_normalized_loss": sum(r["normalized_loss"] for r in top30_rows)
        / len(top30_rows),
        "top30_noise_overlap": {
            "count": top30_noise,
            "fraction": top30_noise / len(top30_rows),
            "definition": "ground-truth meta.noise_injected among top-30 high-loss rows",
        },
        "per_example_loss_file": str(P["outputs_dir"] / "per_example_loss.jsonl"),
        "top30_file": str(top30_path),
        "wall_time_sec": wall,
        "peak_cuda_allocated_gib": mem["cuda_max_allocated_gib"],
        "peak_cuda_reserved_gib": mem["cuda_max_reserved_gib"],
        "peak_rss_gib": mem["rss_gib"],
        "device": model_meta["device"],
    }
    summary_path = P["evals_dir"] / "loss_audit_summary.json"
    C.write_json(summary_path, summary)
    print(
        json.dumps(
            {
                "rows_audited": len(per_example),
                "all_prompt_minus_100": all_prompt_masked,
                "overall_mean_normalized_loss": round(
                    summary["overall_mean_normalized_loss"], 6
                ),
                "top30_mean_normalized_loss": round(
                    summary["top30_mean_normalized_loss"], 6
                ),
                "top30_noise_overlap_count": top30_noise,
                "top30_file": str(top30_path),
                "summary_file": str(summary_path),
                "wall_time_sec": round(wall, 3),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
