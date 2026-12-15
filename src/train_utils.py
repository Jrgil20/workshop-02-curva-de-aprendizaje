#!/usr/bin/env python3
"""Training helpers shared by 03_sanity_overfit.py and 04_train_curve.py."""
from __future__ import annotations

import math
from pathlib import Path

import torch


def apply_lora(model, cfg: dict, lora_cfg: dict, gradient_checkpointing: bool = True):
    from peft import LoraConfig, TaskType, get_peft_model

    lora = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        target_modules=lora_cfg.get("target_modules", "all-linear"),
        bias=str(lora_cfg.get("bias", "none")),
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora)
    if gradient_checkpointing:
        if hasattr(model, "config"):
            model.config.use_cache = False
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    stats = {
        "trainable_params": int(trainable),
        "total_params": int(total),
        "trainable_fraction": trainable / total if total else 0.0,
        "lora": {
            "r": int(lora_cfg.get("r", 16)),
            "lora_alpha": int(lora_cfg.get("lora_alpha", 32)),
            "lora_dropout": float(lora_cfg.get("lora_dropout", 0.05)),
            "target_modules": lora_cfg.get("target_modules", "all-linear"),
            "bias": str(lora_cfg.get("bias", "none")),
        },
        "gradient_checkpointing": bool(gradient_checkpointing),
    }
    return model, stats


def make_optimizer(model, cfg_optimizer: str, lr: float, weight_decay: float):
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("No trainable parameters found")
    fused_requested = str(cfg_optimizer).lower() == "adamw_torch_fused"
    actual = "adamw_torch"
    if fused_requested:
        try:
            opt = torch.optim.AdamW(
                params, lr=lr, weight_decay=weight_decay, fused=True
            )
            actual = "adamw_torch_fused"
        except Exception:
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
            actual = "adamw_torch"
    else:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        actual = str(cfg_optimizer)
    return opt, actual


def make_scheduler(optimizer, total_steps: int, warmup_ratio: float):
    warmup_steps = int(math.floor(total_steps * float(warmup_ratio)))
    if total_steps > 0 and float(warmup_ratio) > 0 and warmup_steps == 0:
        warmup_steps = 0

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = float(step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        progress = min(1.0, max(0.0, progress))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return scheduler, warmup_steps


def save_adapter(model, path: Path) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path))


def count_eval_steps(total_steps: int, steps_per_epoch: int, eval_every_epochs: float) -> list[int]:
    if total_steps <= 0:
        return []
    evals_per_epoch = max(1, int(round(1.0 / float(eval_every_epochs))))
    steps = set()
    for epoch in range(int(cfg_safe_epochs(total_steps, steps_per_epoch))):
        base = epoch * steps_per_epoch
        for k in range(1, evals_per_epoch + 1):
            target = base + int(math.ceil(k * steps_per_epoch / evals_per_epoch))
            target = min(total_steps, max(1, target))
            steps.add(target)
    if total_steps not in steps:
        steps.add(total_steps)
    return sorted(steps)


def cfg_safe_epochs(total_steps: int, steps_per_epoch: int) -> int:
    if steps_per_epoch <= 0:
        return 1
    return int(math.ceil(total_steps / steps_per_epoch))
