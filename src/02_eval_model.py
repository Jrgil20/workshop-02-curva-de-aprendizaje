#!/usr/bin/env python3
"""R1/R6: deterministic batched greedy evaluation on val_set, train_probe and canary."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def load_eval_rows(cfg: dict, P: dict, set_name: str) -> list[dict]:
    if set_name == "canary" or set_name == "canary_set":
        return C.read_jsonl(P["canary_file"])
    return C.read_jsonl(P["splits_dir"] / f"{set_name}.jsonl")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--tag", required=True, help="Model tag, e.g. m0, m25, m50, m100")
    parser.add_argument("--adapter", default="none", help="Adapter path or 'none'")
    parser.add_argument("--model", default=None, help="Explicit model path/id override")
    parser.add_argument("--sets", default=None, help="Comma-separated sets override")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    args = parser.parse_args()

    cfg = C.load_config(args.config)
    C.configure_offline(cfg)
    C.set_determinism(int(cfg.get("seed", 42)))
    P = C.paths(cfg)
    P["evals_dir"].mkdir(parents=True, exist_ok=True)
    schema = C.load_schema(cfg)

    t0 = time.time()
    model, tokenizer, model_meta = C.load_model_with_adapter(
        cfg, model_override=args.model, adapter_arg=args.adapter
    )
    eval_batch_size = int(
        args.batch_size
        if args.batch_size is not None
        else cfg.get("training", {}).get("eval_batch_size", 32)
    )
    max_new_tokens = int(
        args.max_new_tokens
        if args.max_new_tokens is not None
        else cfg.get("training", {}).get("max_new_tokens", 192)
    )
    max_seq_len = int(cfg.get("training", {}).get("max_seq_len", 1024))
    sets = (
        [s.strip() for s in args.sets.split(",") if s.strip()]
        if args.sets
        else list(cfg.get("evaluation", {}).get("sets", ["val_set", "train_probe", "canary"]))
    )

    # Mandatory assistant-only masking check on sample 0 of val_set.
    val_rows = load_eval_rows(cfg, P, "val_set")
    masking_check = C.describe_mask_sample(tokenizer, val_rows[0], cfg, max_seq_len)

    summaries = {}
    for set_name in sets:
        rows = load_eval_rows(cfg, P, set_name)
        if set_name == "canary" or set_name == "canary_set":
            file_set_name = "canary"
            out_rows, summary = C.run_canary_eval_rows(
                model,
                tokenizer,
                rows,
                cfg,
                set_name="canary",
                max_new_tokens=max_new_tokens,
                batch_size=eval_batch_size,
            )
        else:
            file_set_name = set_name
            out_rows, summary = C.run_task_eval_rows(
                model,
                tokenizer,
                rows,
                cfg,
                schema,
                set_name=set_name,
                max_new_tokens=max_new_tokens,
                batch_size=eval_batch_size,
            )
        out_path = P["evals_dir"] / f"{args.tag}_{file_set_name}.jsonl"
        C.write_jsonl(out_path, out_rows)
        summary["predictions_file"] = str(out_path)
        summary["prediction_file_sha256"] = C.sha256_file(out_path)
        if file_set_name == "val_set":
            loss_stats = C.masked_eval_loss(
                model,
                tokenizer,
                rows,
                cfg,
                max_seq_len=max_seq_len,
                batch_size=min(4, max(1, eval_batch_size)),
            )
            summary.update(loss_stats)
        summaries[file_set_name] = summary
        mem = C.memory_snapshot()
        C.append_memory_log(
            P["memory_log"],
            {
                "phase": "eval",
                "tag": args.tag,
                "set": file_set_name,
                "model_ref": model_meta["model_ref"],
                "adapter": model_meta.get("adapter_path"),
                **mem,
            },
        )

    elapsed = time.time() - t0
    mem = C.memory_snapshot()
    result = {
        "experiment": "EXP-02",
        "tag": args.tag,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_meta,
        "adapter_arg": args.adapter,
        "decoding": {
            "do_sample": False,
            "temperature": 0.0,
            "top_p": 1.0,
            "repetition_penalty": 1.0,
            "num_beams": 1,
            "eval_batch_size": eval_batch_size,
            "max_new_tokens": max_new_tokens,
            "left_padding": True,
        },
        "masking_assertion": masking_check,
        "sets": summaries,
        "telemetry": {
            "wall_time_sec": elapsed,
            "peak_cuda_allocated_gib": mem["cuda_max_allocated_gib"],
            "peak_cuda_reserved_gib": mem["cuda_max_reserved_gib"],
            "peak_rss_gib": mem["rss_gib"],
            "device": model_meta["device"],
            "dtype": model_meta["dtype"],
        },
    }
    summary_path = P["evals_dir"] / f"{args.tag}_eval_summary.json"
    C.write_json(summary_path, result)
    print(
        json.dumps(
            {
                "tag": args.tag,
                "model_ref": model_meta["model_ref"],
                "model_resolution": model_meta["model_resolution"],
                "adapter_path": model_meta.get("adapter_path"),
                "sets": {
                    k: {
                        "n": v["n"],
                        "task_metric": v.get("task_metric"),
                        "exact_match_rate": v.get("exact_match_rate"),
                        "schema_valid_rate": v.get("schema_valid_rate"),
                        "canary_score": v.get("canary_score"),
                        "eval_loss": v.get("eval_loss"),
                    }
                    for k, v in summaries.items()
                },
                "masking_assertion_passed": masking_check["prompt_all_minus_100"],
                "wall_time_sec": round(elapsed, 3),
                "summary_file": str(summary_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
