#!/usr/bin/env python3
"""R3-R5: train nested LoRA curve runs (d25/d50/d100) with task-metric checkpoint selection."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import train_utils as T  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--split", required=True, help="d25, d50 or d100")
    parser.add_argument("--tag", required=True, help="Run tag, e.g. m25, m50, m100")
    parser.add_argument("--model", default=None, help="Explicit model path/id override")
    args = parser.parse_args()

    cfg = C.load_config(args.config)
    C.configure_offline(cfg)
    seed = int(cfg.get("training", {}).get("seed", cfg.get("seed", 42)))
    C.set_determinism(seed)
    P = C.paths(cfg)
    schema = C.load_schema(cfg)
    tr = cfg["training"]
    selection_metric = tr.get("checkpoint_selection_metric", "val_task_metric")
    assert selection_metric == "val_task_metric", (
        "INVALID: checkpoint selection must be strictly by val_task_metric, "
        f"got {selection_metric}"
    )

    split_file = P["splits_dir"] / f"{args.split}.jsonl"
    if not split_file.exists():
        raise FileNotFoundError(f"Missing split file: {split_file}")
    train_rows = C.read_jsonl(split_file)
    val_rows = C.read_jsonl(P["splits_dir"] / "val_set.jsonl")
    schema = C.load_schema(cfg)

    t_start = time.time()
    model, tokenizer, model_meta = C.load_base_model_and_tokenizer(
        cfg, model_override=args.model, for_training=True
    )
    lora_cfg = dict(tr.get("lora", {}))
    gradient_checkpointing = bool(tr.get("gradient_checkpointing", True))
    model, lora_stats = T.apply_lora(
        model, cfg, lora_cfg, gradient_checkpointing=gradient_checkpointing
    )

    max_seq_len = int(tr.get("max_seq_len", 1024))
    micro_batch = int(tr.get("micro_batch_size", 4))
    grad_accum = int(tr.get("grad_accum", 4))
    epochs = int(tr.get("epochs", 4))
    lr = float(tr.get("lr", 2e-4))
    weight_decay = float(tr.get("weight_decay", 0.01))
    warmup_ratio = float(tr.get("warmup_ratio", 0.05))
    eval_every = float(tr.get("eval_every_epochs", 0.5))
    eval_batch_size = int(tr.get("eval_batch_size", 32))
    max_new_tokens = int(tr.get("max_new_tokens", 192))

    # Mandatory masking assertion on sample 0 (prints decoded unmasked target).
    masking_check = C.describe_mask_sample(
        tokenizer, train_rows[0], cfg, max_seq_len
    )
    print("MASKING_ASSERTION_SAMPLE0", json.dumps(masking_check, ensure_ascii=False))

    collator = C.AssistantOnlyCollator(tokenizer, max_seq_len, cfg)
    generator = torch.Generator()
    generator.manual_seed(seed)
    drop_last = len(train_rows) >= micro_batch and len(train_rows) % micro_batch == 0
    loader = DataLoader(
        train_rows,
        batch_size=micro_batch,
        shuffle=True,
        collate_fn=collator,
        generator=generator,
        drop_last=drop_last,
    )
    num_batches = len(loader)
    steps_per_epoch = int(math.ceil(num_batches / grad_accum))
    total_steps = steps_per_epoch * epochs
    eval_steps = T.count_eval_steps(total_steps, steps_per_epoch, eval_every)

    optimizer, optimizer_actual = T.make_optimizer(
        model, tr.get("optimizer", "adamw_torch_fused"), lr, weight_decay
    )
    scheduler, warmup_steps = T.make_scheduler(optimizer, total_steps, warmup_ratio)

    device = C.get_device()
    checkpoints_dir = P["checkpoints_dir"]
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_dir = checkpoints_dir / f"{args.tag}_best"

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    accum_loss = 0.0
    accum_count = 0
    train_loss_since_eval: list[float] = []
    step_history: list[dict] = []
    eval_history: list[dict] = []
    best_metric = -1.0
    best_entry = None
    argmin_eval_loss = None
    first_batch_asserted = False
    first_batch_mask_record = None

    for epoch in range(epochs):
        for batch_idx, batch in enumerate(loader):
            if not first_batch_asserted:
                labels = batch["labels"]
                p_lens = batch["prompt_lengths"].tolist()
                a_lens = batch["assistant_lengths"].tolist()
                for i in range(labels.shape[0]):
                    plen = int(p_lens[i])
                    assert torch.all(labels[i, :plen] == -100), "batch prompt not -100"
                    non_masked = int((labels[i] != -100).sum().item())
                    assert non_masked == int(a_lens[i]), (
                        f"batch target count {non_masked} != assistant_len {a_lens[i]}"
                    )
                first_batch_asserted = True
                first_batch_mask_record = {
                    "passed": True,
                    "batch_size": int(labels.shape[0]),
                    "prompt_tokens": p_lens,
                    "assistant_tokens": a_lens,
                    "sample0_prompt_all_minus_100": True,
                }
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            assert torch.isfinite(loss), f"non-finite loss at step {global_step}"
            (loss / grad_accum).backward()
            accum_loss += float(loss.detach().item())
            accum_count += 1

            is_last_batch = batch_idx + 1 == num_batches
            if (batch_idx + 1) % grad_accum == 0 or is_last_batch:
                step_lr = float(optimizer.param_groups[0]["lr"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                avg_loss = accum_loss / max(1, accum_count)
                accum_loss = 0.0
                accum_count = 0
                train_loss_since_eval.append(avg_loss)
                step_history.append(
                    {
                        "step": global_step,
                        "epoch": global_step / steps_per_epoch,
                        "train_loss": avg_loss,
                        "lr": step_lr,
                    }
                )

                if global_step in eval_steps:
                    eval_t0 = time.time()
                    model.eval()
                    val_rows_out, val_summary = C.run_task_eval_rows(
                        model,
                        tokenizer,
                        val_rows,
                        cfg,
                        schema,
                        set_name="val_set",
                        max_new_tokens=max_new_tokens,
                        batch_size=eval_batch_size,
                    )
                    loss_stats = C.masked_eval_loss(
                        model,
                        tokenizer,
                        val_rows,
                        cfg,
                        max_seq_len=max_seq_len,
                        batch_size=min(4, max(1, eval_batch_size)),
                    )
                    train_loss_avg = (
                        sum(train_loss_since_eval) / len(train_loss_since_eval)
                        if train_loss_since_eval
                        else avg_loss
                    )
                    train_loss_since_eval = []
                    entry = {
                        "step": global_step,
                        "epoch": round(global_step / steps_per_epoch, 4),
                        "train_loss": float(train_loss_avg),
                        "eval_loss": float(loss_stats["eval_loss"]),
                        "val_task_metric": float(val_summary["task_metric"]),
                        "val_exact_match_rate": float(val_summary["exact_match_rate"]),
                        "val_schema_valid_rate": float(val_summary["schema_valid_rate"]),
                        "val_categoria_macro_f1": float(
                            val_summary["categoria_macro_f1"]
                        ),
                        "val_n": int(val_summary["n"]),
                        "eval_wall_time_sec": round(time.time() - eval_t0, 3),
                        "lr": step_lr,
                    }
                    eval_history.append(entry)
                    if argmin_eval_loss is None or entry["eval_loss"] < argmin_eval_loss["eval_loss"]:
                        argmin_eval_loss = dict(entry)
                    improved = entry["val_task_metric"] > best_metric
                    if improved:
                        best_metric = entry["val_task_metric"]
                        best_entry = dict(entry)
                        best_entry["checkpoint_dir"] = str(best_ckpt_dir)
                        best_entry["selection_metric"] = "val_task_metric"
                        T.save_adapter(model, best_ckpt_dir)
                    mem = C.memory_snapshot()
                    C.append_memory_log(
                        P["memory_log"],
                        {
                            "phase": "train_eval",
                            "tag": args.tag,
                            "split": args.split,
                            "step": global_step,
                            "epoch": entry["epoch"],
                            "val_task_metric": entry["val_task_metric"],
                            "eval_loss": entry["eval_loss"],
                            "checkpoint_saved": bool(improved),
                            "model_ref": model_meta["model_ref"],
                            **mem,
                        },
                    )
                    model.train()
                    if hasattr(model, "config"):
                        model.config.use_cache = False

    assert best_entry is not None, "Training finished without saving a best checkpoint"
    assert abs(best_entry["val_task_metric"] - max(
        e["val_task_metric"] for e in eval_history
    )) < 1e-12, "Best checkpoint not selected by maximum val_task_metric"
    wall_time = time.time() - t_start
    mem = C.memory_snapshot()
    C.append_memory_log(
        P["memory_log"],
        {
            "phase": "train_final",
            "tag": args.tag,
            "split": args.split,
            "step": global_step,
            "epoch": epochs,
            "model_ref": model_meta["model_ref"],
            **mem,
        },
    )
    history = {
        "experiment": "EXP-02",
        "tag": args.tag,
        "split": args.split,
        "split_file": str(split_file),
        "split_rows": len(train_rows),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_meta,
        "lora_stats": lora_stats,
        "training_config": {
            "seed": seed,
            "epochs": epochs,
            "micro_batch_size": micro_batch,
            "grad_accum": grad_accum,
            "effective_batch_size": micro_batch * grad_accum,
            "max_seq_len": max_seq_len,
            "lr": lr,
            "weight_decay": weight_decay,
            "warmup_ratio": warmup_ratio,
            "warmup_steps": warmup_steps,
            "scheduler": tr.get("scheduler", "cosine"),
            "optimizer_requested": tr.get("optimizer", "adamw_torch_fused"),
            "optimizer_actual": optimizer_actual,
            "gradient_checkpointing": gradient_checkpointing,
            "eval_every_epochs": eval_every,
            "eval_batch_size": eval_batch_size,
            "max_new_tokens": max_new_tokens,
            "checkpoint_selection_metric": selection_metric,
        },
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "num_batches_per_epoch": num_batches,
        "warmup_steps": warmup_steps,
        "optimizer_actual": optimizer_actual,
        "drop_last": drop_last,
        "eval_steps": eval_steps,
        "checkpoint_selection_metric": "val_task_metric",
        "checkpoint_selection_assertion_passed": True,
        "masking_assertion": masking_check,
        "first_batch_masking_assertion": first_batch_mask_record,
        "step_history": step_history,
        "eval_history": eval_history,
        "time_series": eval_history,
        "best": best_entry,
        "argmin_eval_loss": argmin_eval_loss,
        "best_selected_by_val_metric_not_loss": True,
        "best_delta_vs_argmin_loss_step": (
            None
            if argmin_eval_loss is None
            else best_entry["step"] - argmin_eval_loss["step"]
        ),
        "checkpoint_dir": str(best_ckpt_dir),
        "wall_time_sec": wall_time,
        "peak_cuda_allocated_gib": mem["cuda_max_allocated_gib"],
        "peak_cuda_reserved_gib": mem["cuda_max_reserved_gib"],
        "peak_rss_gib": mem["rss_gib"],
        "device": model_meta["device"],
    }
    history_path = P["evals_dir"] / f"train_{args.tag}_history.json"
    C.write_json(history_path, history)
    print(
        json.dumps(
            {
                "tag": args.tag,
                "split": args.split,
                "rows": len(train_rows),
                "steps_per_epoch": steps_per_epoch,
                "total_steps": total_steps,
                "eval_count": len(eval_history),
                "best": best_entry,
                "argmin_eval_loss": argmin_eval_loss,
                "optimizer_actual": optimizer_actual,
                "masking_assertion_passed": masking_check["prompt_all_minus_100"],
                "wall_time_sec": round(wall_time, 3),
                "history_file": str(history_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
