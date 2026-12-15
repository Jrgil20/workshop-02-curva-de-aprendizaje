#!/usr/bin/env python3
"""R2-SANITY: 64-clean-example overfit gate (dropout=0, wd=0, 25 epochs) with abort diagnostics."""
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


def template_diagnostics(tokenizer, cfg: dict, sample_row: dict, max_seq_len: int) -> dict:
    rendered = C.render_chat_prompt(tokenizer, sample_row["prompt"], cfg)
    enc = C.encode_example(tokenizer, sample_row["prompt"], sample_row["output"], max_seq_len, cfg)
    im_end_id = C._special_token_id(tokenizer, "<|im_end|>")
    im_start_id = C._special_token_id(tokenizer, "<|im_start|>")
    chat_template = getattr(tokenizer, "chat_template", "") or ""
    return {
        "chat_template_present": bool(chat_template),
        "chat_template_has_enable_thinking": "enable_thinking" in chat_template,
        "enable_thinking_requested": bool(cfg.get("model", {}).get("enable_thinking", False)),
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "im_start_token_id": im_start_id,
        "im_end_token_id": im_end_id,
        "assistant_eos_id_used": C.assistant_eos_id(tokenizer),
        "rendered_prompt_tail": rendered[-220:],
        "rendered_prompt_token_count": len(
            tokenizer(rendered, add_special_tokens=False).input_ids
        ),
        "sample_prompt_all_minus_100": C.assert_prompt_masked(enc, enc["prompt_len"])[
            "prompt_all_minus_100"
        ],
        "sample_assistant_tokens": enc["assistant_len"],
        "sample_unmasked_target_text": tokenizer.decode(enc["assistant_target_ids"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    cfg = C.load_config(args.config)
    C.configure_offline(cfg)
    seed = int(cfg.get("seed", 42))
    C.set_determinism(seed)
    P = C.paths(cfg)
    sa = cfg["sanity"]
    schema = C.load_schema(cfg)
    sanity_path = P["splits_dir"] / "sanity_64.jsonl"
    rows = C.read_jsonl(sanity_path)
    assert len(rows) == 64, f"sanity_64 must have 64 rows, got {len(rows)}"
    for r in rows:
        assert not r.get("meta", {}).get("noise_injected", False), (
            f"sanity row {r['id']} is noisy"
        )

    t0 = time.time()
    model, tokenizer, model_meta = C.load_base_model_and_tokenizer(
        cfg, model_override=args.model, for_training=True
    )
    lora_cfg = {
        "r": int(cfg["training"]["lora"]["r"]),
        "lora_alpha": int(cfg["training"]["lora"]["lora_alpha"]),
        "lora_dropout": float(sa.get("lora_dropout", 0.0)),
        "target_modules": cfg["training"]["lora"].get("target_modules", "all-linear"),
        "bias": cfg["training"]["lora"].get("bias", "none"),
    }
    gradient_checkpointing = bool(sa.get("gradient_checkpointing", True))
    model, lora_stats = T.apply_lora(
        model, cfg, lora_cfg, gradient_checkpointing=gradient_checkpointing
    )

    max_seq_len = int(sa.get("max_seq_len", 1024))
    micro_batch = int(sa.get("micro_batch_size", 4))
    grad_accum = int(sa.get("grad_accum", 4))
    epochs = int(sa.get("epochs", 25))
    lr = float(sa.get("lr", 2e-4))
    weight_decay = float(sa.get("weight_decay", 0.0))
    warmup_ratio = float(sa.get("warmup_ratio", 0.05))
    eval_batch_size = int(sa.get("eval_batch_size", 32))
    max_new_tokens = int(sa.get("max_new_tokens", 192))

    masking_check = C.describe_mask_sample(tokenizer, rows[0], cfg, max_seq_len)
    tpl_diag = template_diagnostics(tokenizer, cfg, rows[0], max_seq_len)
    print("MASKING_ASSERTION_SAMPLE0", json.dumps(masking_check, ensure_ascii=False))

    collator = C.AssistantOnlyCollator(tokenizer, max_seq_len, cfg)
    generator = torch.Generator()
    generator.manual_seed(seed)
    drop_last = len(rows) >= micro_batch and len(rows) % micro_batch == 0
    loader = DataLoader(
        rows,
        batch_size=micro_batch,
        shuffle=True,
        collate_fn=collator,
        generator=generator,
        drop_last=drop_last,
    )
    steps_per_epoch = int(math.ceil(len(loader) / grad_accum))
    total_steps = steps_per_epoch * epochs
    optimizer, optimizer_actual = T.make_optimizer(
        model, sa.get("optimizer", "adamw_torch_fused"), lr, weight_decay
    )
    scheduler, warmup_steps = T.make_scheduler(optimizer, total_steps, warmup_ratio)

    device = C.get_device()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    accum_loss = 0.0
    accum_count = 0
    step_losses = []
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
                    assert torch.all(labels[i, :plen] == -100)
                    assert int((labels[i] != -100).sum().item()) == int(a_lens[i])
                first_batch_asserted = True
                first_batch_mask_record = {
                    "passed": True,
                    "prompt_tokens": p_lens,
                    "assistant_tokens": a_lens,
                }
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(
                input_ids=input_ids, attention_mask=attention_mask, labels=labels
            )
            loss = outputs.loss
            assert torch.isfinite(loss)
            (loss / grad_accum).backward()
            accum_loss += float(loss.detach().item())
            accum_count += 1
            is_last = batch_idx + 1 == len(loader)
            if (batch_idx + 1) % grad_accum == 0 or is_last:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                avg_loss = accum_loss / max(1, accum_count)
                accum_loss = 0.0
                accum_count = 0
                step_losses.append(
                    {
                        "step": global_step,
                        "epoch": round(global_step / steps_per_epoch, 4),
                        "train_loss": avg_loss,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                    }
                )

    # Final greedy evaluation + assistant-only loss on sanity_64.
    model.eval()
    out_rows, summary = C.run_task_eval_rows(
        model,
        tokenizer,
        rows,
        cfg,
        schema,
        set_name="sanity_64",
        max_new_tokens=max_new_tokens,
        batch_size=eval_batch_size,
    )
    loss_stats = C.masked_eval_loss(
        model,
        tokenizer,
        rows,
        cfg,
        max_seq_len=max_seq_len,
        batch_size=min(4, max(1, eval_batch_size)),
    )
    acc = float(summary["task_metric"])
    final_loss = float(loss_stats["eval_loss"])
    abort_acc_floor = float(sa.get("abort_acc_floor", 0.90))
    abort_loss_ceiling = float(sa.get("abort_loss_ceiling", 0.10))
    pass_acc = float(sa.get("pass_acc", 0.95))
    pass_loss = float(sa.get("pass_loss", 0.05))

    abort_reasons = []
    if acc < abort_acc_floor:
        abort_reasons.append(
            f"sanity_acc {acc:.4f} < abort floor {abort_acc_floor:.2f}"
        )
    if final_loss >= abort_loss_ceiling:
        abort_reasons.append(
            f"final_loss {final_loss:.4f} >= abort ceiling {abort_loss_ceiling:.2f}"
        )
    aborted = len(abort_reasons) > 0
    if aborted:
        verdict = "ABORT"
    elif acc >= pass_acc and final_loss < pass_loss:
        verdict = "PASS"
    else:
        verdict = "WARN_FLOOR_ONLY"

    wall = time.time() - t0
    mem = C.memory_snapshot()
    C.append_memory_log(
        P["memory_log"],
        {
            "phase": "sanity",
            "tag": "sanity",
            "verdict": verdict,
            "accuracy": acc,
            "final_loss": final_loss,
            "model_ref": model_meta["model_ref"],
            **mem,
        },
    )
    report = {
        "experiment": "EXP-02",
        "tag": "sanity",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": verdict,
        "aborted": aborted,
        "passed_strict": verdict == "PASS",
        "criteria": {
            "pass_acc": pass_acc,
            "pass_loss": pass_loss,
            "abort_acc_floor": abort_acc_floor,
            "abort_loss_ceiling": abort_loss_ceiling,
            "observed_accuracy": acc,
            "observed_final_loss": final_loss,
        },
        "abort_reasons": abort_reasons,
        "summary": summary,
        "loss_stats": loss_stats,
        "final_train_batch_loss": step_losses[-1]["train_loss"] if step_losses else None,
        "min_step_train_loss": min(s["train_loss"] for s in step_losses) if step_losses else None,
        "step_losses": step_losses,
        "model": model_meta,
        "lora_stats": lora_stats,
        "training_config": {
            "epochs": epochs,
            "micro_batch_size": micro_batch,
            "grad_accum": grad_accum,
            "effective_batch_size": micro_batch * grad_accum,
            "max_seq_len": max_seq_len,
            "lr": lr,
            "weight_decay": weight_decay,
            "lora_dropout": lora_cfg["lora_dropout"],
            "warmup_ratio": warmup_ratio,
            "warmup_steps": warmup_steps,
            "scheduler": "cosine",
            "optimizer_requested": sa.get("optimizer", "adamw_torch_fused"),
            "optimizer_actual": optimizer_actual,
            "gradient_checkpointing": gradient_checkpointing,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "drop_last": drop_last,
        },
        "masking_assertion": masking_check,
        "first_batch_masking_assertion": first_batch_mask_record,
        "template_diagnostics": tpl_diag,
        "lr_diagnostics": {
            "lr": lr,
            "warmup_steps": warmup_steps,
            "total_steps": total_steps,
            "optimizer_requested": sa.get("optimizer", "adamw_torch_fused"),
            "optimizer_actual": optimizer_actual,
            "weight_decay": weight_decay,
            "quantization": "none (BF16 base on CUDA; float32 CPU dry-run)",
            "model_dtype": model_meta["dtype"],
            "device": model_meta["device"],
        },
        "wall_time_sec": wall,
        "peak_cuda_allocated_gib": mem["cuda_max_allocated_gib"],
        "peak_cuda_reserved_gib": mem["cuda_max_reserved_gib"],
        "peak_rss_gib": mem["rss_gib"],
    }
    report_path = P["evals_dir"] / "sanity_report.json"
    C.write_json(report_path, report)
    pred_path = P["evals_dir"] / "sanity_predicted.jsonl"
    C.write_jsonl(pred_path, out_rows)
    print(
        json.dumps(
            {
                "verdict": verdict,
                "aborted": aborted,
                "accuracy": acc,
                "final_loss": final_loss,
                "final_train_batch_loss": report["final_train_batch_loss"],
                "steps": total_steps,
                "abort_reasons": abort_reasons,
                "report_file": str(report_path),
                "masking_assertion_passed": masking_check["prompt_all_minus_100"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if aborted:
        print("=== SANITY OVERFIT ABORT DIAGNOSTIC ===")
        print("a) Chat template/special tokens:", json.dumps(tpl_diag, ensure_ascii=False, indent=2))
        print("b) Loss masking (-100 prompt):", json.dumps(masking_check, ensure_ascii=False, indent=2))
        print("c) LR/optimizer/quantization:", json.dumps(report["lr_diagnostics"], ensure_ascii=False, indent=2))
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
