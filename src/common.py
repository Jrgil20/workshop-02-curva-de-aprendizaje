#!/usr/bin/env python3
"""Shared utilities for EXP-02 (config, model resolution, chat/masking, eval, telemetry)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import subprocess
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import yaml

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None

try:
    import jsonschema
except Exception:  # pragma: no cover
    jsonschema = None


# ---------------------------------------------------------------------------
# Config / paths
# ---------------------------------------------------------------------------

def load_config(path: str | Path) -> dict:
    cfg_path = Path(path).resolve()
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid config at {cfg_path}")
    cfg["_config_path"] = str(cfg_path)
    cfg["_root"] = str(cfg_path.parent)
    return cfg


def cfg_path(cfg: dict, value: str | Path) -> Path:
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = Path(cfg["_root"]) / p
    return p


def paths(cfg: dict) -> dict:
    p = cfg.get("paths", {})
    root = Path(cfg["_root"])
    data_dir = cfg_path(cfg, p.get("data_dir", "data"))
    raw_dir = cfg_path(cfg, p.get("raw_dir", str(data_dir / "raw")))
    splits_dir = cfg_path(cfg, p.get("splits_dir", str(data_dir / "splits")))
    outputs_dir = cfg_path(cfg, p.get("outputs_dir", "outputs"))
    checkpoints_dir = cfg_path(
        cfg, p.get("checkpoints_dir", str(outputs_dir / "checkpoints"))
    )
    evals_dir = cfg_path(cfg, p.get("evals_dir", str(outputs_dir / "evals")))
    results_dir = cfg_path(cfg, p.get("results_dir", "results"))
    manifest = cfg_path(
        cfg, p.get("manifest", str(splits_dir / "split_manifest.json"))
    )
    schema_path = cfg_path(
        cfg, p.get("schema_path", str(data_dir / "schema.json"))
    )
    canary_file = cfg_path(
        cfg, p.get("canary_file", str(raw_dir / "canary_set.jsonl"))
    )
    return {
        "root": root,
        "data_dir": data_dir,
        "raw_dir": raw_dir,
        "splits_dir": splits_dir,
        "outputs_dir": outputs_dir,
        "checkpoints_dir": checkpoints_dir,
        "evals_dir": evals_dir,
        "results_dir": results_dir,
        "manifest": manifest,
        "schema_path": schema_path,
        "canary_file": canary_file,
        "corpus_file": raw_dir / "corpus.jsonl",
        "memory_log": outputs_dir / "memory_log.jsonl",
    }


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=_json_default)
        f.write("\n")


def _json_default(obj: Any):
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_schema(cfg: dict) -> dict:
    with paths(cfg)["schema_path"].open("r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Determinism / offline / model resolution
# ---------------------------------------------------------------------------

def configure_offline(cfg: dict) -> None:
    model_cfg = cfg.get("model", {})
    if model_cfg.get("hf_hub_offline", True):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def set_determinism(seed: int) -> None:
    configure_offline({"model": {"hf_hub_offline": True}})
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        from transformers import set_seed as hf_set_seed

        hf_set_seed(seed)
    except Exception:
        pass


def resolve_model_ref(cfg: dict, override: str | None = None) -> tuple[str, str]:
    """Return (model_ref, resolution_source).

    Priority: explicit --model / model.path; Spark local weights directory;
    then HF model id (offline/local_files_only).
    """
    model_cfg = cfg.get("model", {})
    if override:
        if override.lower() == "fallback":
            fb = model_cfg.get("fallback_id")
            if not fb:
                raise ValueError("No model.fallback_id configured")
            return fb, "cli_fallback_id"
        return override, "cli_override"
    explicit = model_cfg.get("path")
    if explicit and Path(explicit).expanduser().exists():
        return str(Path(explicit).expanduser()), "config_model_path"
    candidates = []
    for item in model_cfg.get("local_paths", []) or []:
        candidates.append(Path(item).expanduser())
    candidates.append(Path("/home/ucab-spark1/models/qwen3-4b-instruct"))
    candidates.append(Path.home() / "models" / "qwen3-4b-instruct")
    for cand in candidates:
        if cand.exists():
            return str(cand), "spark_local_weights"
    model_id = model_cfg.get("id")
    if not model_id:
        raise ValueError("No model id configured and no local model path found")
    return model_id, "hf_id_offline"


def resolve_adapter(cfg: dict, adapter_arg: str | None) -> Path | None:
    if adapter_arg is None:
        return None
    if str(adapter_arg).lower() in {"none", "base", "null", ""}:
        return None
    raw = Path(str(adapter_arg)).expanduser()
    if raw.is_absolute():
        if raw.exists():
            return raw
        raise FileNotFoundError(f"Adapter path does not exist: {raw}")
    direct = cfg_path(cfg, raw)
    if direct.exists():
        return direct
    ckpts = paths(cfg)["checkpoints_dir"]
    alt = ckpts / raw.name
    if alt.exists():
        return alt
    raise FileNotFoundError(
        f"Adapter path not found: tried {direct} and {alt}"
    )


def load_tokenizer(cfg: dict, model_ref: str):
    from transformers import AutoTokenizer

    model_cfg = cfg.get("model", {})
    local_only = bool(model_cfg.get("local_files_only", True))
    try:
        tok = AutoTokenizer.from_pretrained(
            model_ref,
            local_files_only=local_only,
            trust_remote_code=False,
            use_fast=True,
        )
    except Exception as exc:
        tokenizer_id = model_cfg.get("tokenizer_id")
        if tokenizer_id and tokenizer_id != model_ref:
            tok = AutoTokenizer.from_pretrained(
                tokenizer_id,
                local_files_only=local_only,
                trust_remote_code=False,
                use_fast=True,
            )
        else:
            raise exc
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def model_dtype(cfg: dict) -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    dtype_name = str(cfg.get("model", {}).get("dtype", "bfloat16")).lower()
    return {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }.get(dtype_name, torch.bfloat16)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_base_model_and_tokenizer(
    cfg: dict,
    model_override: str | None = None,
    for_training: bool = False,
):
    from transformers import AutoModelForCausalLM

    configure_offline(cfg)
    model_ref, resolution = resolve_model_ref(cfg, model_override)
    local_only = bool(cfg.get("model", {}).get("local_files_only", True))
    tokenizer = load_tokenizer(cfg, model_ref)
    dtype = model_dtype(cfg)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_ref,
            dtype=dtype,
            local_files_only=local_only,
            trust_remote_code=False,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_ref,
            torch_dtype=dtype,
            local_files_only=local_only,
            trust_remote_code=False,
        )
    device = get_device()
    model.to(device)
    if for_training:
        model.config.use_cache = False
    else:
        model.eval()
    meta = {
        "model_ref": model_ref,
        "model_resolution": resolution,
        "model_id": cfg.get("model", {}).get("id", model_ref),
        "dtype": str(dtype).replace("torch.", ""),
        "device": str(device),
        "enable_thinking": bool(cfg.get("model", {}).get("enable_thinking", False)),
    }
    return model, tokenizer, meta


def load_model_with_adapter(
    cfg: dict,
    model_override: str | None = None,
    adapter_arg: str | None = None,
):
    from peft import PeftModel

    model, tokenizer, meta = load_base_model_and_tokenizer(
        cfg, model_override=model_override, for_training=False
    )
    adapter_path = resolve_adapter(cfg, adapter_arg)
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path))
        model.to(get_device())
        model.eval()
        meta["adapter_path"] = str(adapter_path)
    else:
        meta["adapter_path"] = None
    return model, tokenizer, meta


# ---------------------------------------------------------------------------
# Chat template / assistant-only masking
# ---------------------------------------------------------------------------

def render_chat_prompt(tokenizer, prompt: str, cfg: dict) -> str:
    enable_thinking = bool(cfg.get("model", {}).get("enable_thinking", False))
    messages = [{"role": "user", "content": prompt}]
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
    im_start = "<|im_start|>"
    im_end = "<|im_end|>"
    return (
        f"{im_start}user\n{prompt}{im_end}\n"
        f"{im_start}assistant\n"
    )


def _special_token_id(tokenizer, token: str) -> int | None:
    try:
        idx = tokenizer.convert_tokens_to_ids(token)
        if idx is None:
            return None
        if idx == getattr(tokenizer, "unk_token_id", None) and token != getattr(
            tokenizer, "unk_token", None
        ):
            return None
        return int(idx)
    except Exception:
        return None


def assistant_eos_id(tokenizer) -> int:
    im_end = _special_token_id(tokenizer, "<|im_end|>")
    if im_end is not None:
        return im_end
    if tokenizer.eos_token_id is not None:
        return int(tokenizer.eos_token_id)
    raise ValueError("Tokenizer has neither <|im_end|> nor eos_token_id")


def generation_eos_ids(tokenizer) -> list[int]:
    ids = []
    eos = assistant_eos_id(tokenizer)
    ids.append(eos)
    if tokenizer.eos_token_id is not None and int(tokenizer.eos_token_id) not in ids:
        ids.append(int(tokenizer.eos_token_id))
    return ids


def encode_example(
    tokenizer,
    prompt: str,
    response: str,
    max_seq_len: int,
    cfg: dict,
) -> dict:
    prompt_text = render_chat_prompt(tokenizer, prompt, cfg)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
    answer_ids = tokenizer(response.strip(), add_special_tokens=False).input_ids
    eos_id = assistant_eos_id(tokenizer)
    answer_ids = list(answer_ids) + [eos_id]
    truncated = False
    if len(answer_ids) >= max_seq_len:
        # Extremely defensive: keep the final eos token.
        answer_ids = answer_ids[: max_seq_len - 1] + [answer_ids[-1]]
        truncated = True
    overflow = len(prompt_ids) + len(answer_ids) - max_seq_len
    if overflow > 0:
        prompt_ids = prompt_ids[overflow:]
        truncated = True
    input_ids = list(prompt_ids) + list(answer_ids)
    labels = [-100] * len(prompt_ids) + list(answer_ids)
    assert len(input_ids) == len(labels)
    assert all(x == -100 for x in labels[: len(prompt_ids)])
    assert all(x != -100 for x in labels[len(prompt_ids):])
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
        "prompt_len": len(prompt_ids),
        "assistant_len": len(answer_ids),
        "assistant_target_ids": list(answer_ids),
        "truncated": truncated,
    }


class AssistantOnlyCollator:
    """Tokenizes prompt/response pairs with labels=-100 on every prompt token."""

    def __init__(self, tokenizer, max_seq_len: int, cfg: dict):
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.cfg = cfg

    def __call__(self, examples: list[dict]) -> dict:
        encoded = [
            encode_example(
                self.tokenizer,
                ex["prompt"],
                ex["output"],
                self.max_seq_len,
                self.cfg,
            )
            for ex in examples
        ]
        max_len = max(len(e["input_ids"]) for e in encoded)
        pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else assistant_eos_id(self.tokenizer)
        )
        input_ids, attention_mask, labels = [], [], []
        prompt_lengths, assistant_lengths = [], []
        for e in encoded:
            n_pad = max_len - len(e["input_ids"])
            input_ids.append(e["input_ids"] + [pad_id] * n_pad)
            attention_mask.append(e["attention_mask"] + [0] * n_pad)
            labels.append(e["labels"] + [-100] * n_pad)
            prompt_lengths.append(e["prompt_len"])
            assistant_lengths.append(e["assistant_len"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "prompt_lengths": torch.tensor(prompt_lengths, dtype=torch.long),
            "assistant_lengths": torch.tensor(assistant_lengths, dtype=torch.long),
        }


def assert_prompt_masked(encoded: dict, prompt_len: int | None = None) -> dict:
    labels = encoded["labels"]
    if isinstance(labels, torch.Tensor):
        labels = labels.tolist()
    if prompt_len is None:
        prompt_len = int(encoded.get("prompt_len", 0))
    assert all(x == -100 for x in labels[:prompt_len]), "prompt token not masked"
    assert all(x != -100 for x in labels[prompt_len:]), "assistant token masked"
    non_masked = [x for x in labels if x != -100]
    if "assistant_target_ids" in encoded:
        assert non_masked == list(encoded["assistant_target_ids"])
    return {
        "passed": True,
        "prompt_tokens": prompt_len,
        "assistant_tokens": len(non_masked),
        "prompt_all_minus_100": True,
    }


def describe_mask_sample(tokenizer, row: dict, cfg: dict, max_seq_len: int) -> dict:
    enc = encode_example(
        tokenizer, row["prompt"], row["output"], max_seq_len, cfg
    )
    info = assert_prompt_masked(enc, enc["prompt_len"])
    prompt_text = tokenizer.decode(enc["input_ids"][: enc["prompt_len"]])
    target_text = tokenizer.decode(enc["assistant_target_ids"])
    info.update(
        {
            "example_id": row.get("id"),
            "prompt_tokens": enc["prompt_len"],
            "assistant_tokens": enc["assistant_len"],
            "unmasked_target_text": target_text,
            "prompt_end_preview": prompt_text[-160:],
        }
    )
    return info


# ---------------------------------------------------------------------------
# Generation / evaluation
# ---------------------------------------------------------------------------

def _batched(seq, batch_size: int):
    for i in range(0, len(seq), batch_size):
        yield seq[i : i + batch_size]


def greedy_generate(
    model,
    tokenizer,
    prompts: list[str],
    cfg: dict,
    max_new_tokens: int | None = None,
    batch_size: int | None = None,
) -> list[dict]:
    """Batched greedy decoding (temperature=0, top_p=1.0, no repetition penalty)."""
    gen_cfg = cfg.get("generation", {})
    model_cfg = cfg.get("model", {})
    max_new_tokens = int(
        max_new_tokens
        if max_new_tokens is not None
        else cfg.get("training", {}).get("max_new_tokens", 192)
    )
    batch_size = int(
        batch_size
        if batch_size is not None
        else cfg.get("training", {}).get("eval_batch_size", 32)
    )
    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id
    eos_ids = generation_eos_ids(tokenizer)
    eos_primary = eos_ids[0]
    was_training = model.training
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True

    results: list[dict] = []
    render_cache: dict[str, str] = {}
    with torch.no_grad():
        for batch_prompts in _batched(prompts, batch_size):
            rendered = []
            for p in batch_prompts:
                if p not in render_cache:
                    render_cache[p] = render_chat_prompt(tokenizer, p, cfg)
                rendered.append(render_cache[p])
            enc = tokenizer(
                rendered,
                return_tensors="pt",
                padding=True,
                truncation=False,
                add_special_tokens=False,
            )
            input_len = enc["input_ids"].shape[1]
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            do_sample = bool(gen_cfg.get("do_sample", False))
            gen_kwargs = dict(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                num_beams=int(gen_cfg.get("num_beams", 1)),
                repetition_penalty=float(gen_cfg.get("repetition_penalty", 1.0)),
                pad_token_id=pad_id,
                eos_token_id=eos_primary,
                use_cache=True,
            )
            if do_sample:
                # Only sampling mode uses temperature/top_p; greedy (temperature=0)
                # is implemented deterministically with do_sample=False.
                gen_kwargs["temperature"] = float(gen_cfg.get("temperature", 1.0)) or 1.0
                gen_kwargs["top_p"] = float(gen_cfg.get("top_p", 1.0))
            try:
                output = model.generate(**gen_kwargs)
            except Exception:
                gen_kwargs.pop("temperature", None)
                gen_kwargs.pop("top_p", None)
                gen_kwargs["do_sample"] = False
                output = model.generate(**gen_kwargs)
            new_tokens = output[:, input_len:]
            for row_ids in new_tokens:
                ids = row_ids.tolist()
                # Stop at first eos if present.
                stop_idx = None
                for j, tok in enumerate(ids):
                    if tok in eos_ids:
                        stop_idx = j
                        break
                if stop_idx is not None:
                    trimmed = ids[:stop_idx]
                    truncated = False
                else:
                    non_pad = [x for x in ids if x != pad_id]
                    trimmed = non_pad[:max_new_tokens]
                    truncated = len(trimmed) >= max_new_tokens
                text = tokenizer.decode(
                    trimmed, skip_special_tokens=True
                ).strip()
                results.append({"prediction": text, "truncated": truncated})
    if was_training:
        model.train()
    return results


def _parse_json_strict(text: str):
    return json.loads(text.strip())


def _canonical_task_object(obj: dict) -> dict:
    out = dict(obj)
    if isinstance(out.get("etiquetas"), list):
        out["etiquetas"] = sorted(out["etiquetas"])
    return out


def _validate_schema(instance: Any, schema: dict) -> bool:
    if jsonschema is None:
        return False
    validator = jsonschema.Draft202012Validator(schema)
    return validator.is_valid(instance)


def _looks_like_hallucination(obj: Any, schema: dict) -> bool:
    if not isinstance(obj, dict):
        return False
    props = schema.get("properties", {})
    extra_keys = set(obj.keys()) - set(props.keys())
    if extra_keys:
        return True
    for key, spec in props.items():
        if key not in obj:
            continue
        if "enum" in spec and obj[key] not in spec["enum"]:
            return True
        if key == "etiquetas" and isinstance(obj[key], list):
            tag_enum = set(spec.get("items", {}).get("enum", []))
            if tag_enum and any(t not in tag_enum for t in obj[key]):
                return True
    return False


def score_task_prediction(
    expected: str,
    prediction: str,
    schema: dict,
    truncated: bool = False,
) -> dict:
    result = {
        "json_parse_ok": False,
        "schema_valid": False,
        "exact_match": False,
        "primary_failure_tag": None,
        "failure_tags": [],
        "predicted_obj": None,
        "expected_obj": None,
    }
    try:
        expected_obj = _parse_json_strict(expected)
        result["expected_obj"] = expected_obj
    except Exception:
        expected_obj = None
    try:
        pred_obj = _parse_json_strict(prediction)
        result["json_parse_ok"] = True
        result["predicted_obj"] = pred_obj
    except Exception:
        pred_obj = None

    if pred_obj is not None:
        schema_valid = _validate_schema(pred_obj, schema)
        result["schema_valid"] = schema_valid
        if schema_valid and expected_obj is not None:
            exact = _canonical_task_object(pred_obj) == _canonical_task_object(
                expected_obj
            )
            result["exact_match"] = bool(exact)
        if result["exact_match"]:
            return result
        tags = []
        if truncated and not result["schema_valid"]:
            tags.append("truncation")
            result["primary_failure_tag"] = "truncation"
        elif not schema_valid:
            if _looks_like_hallucination(pred_obj, schema):
                tags.append("hallucination")
                result["primary_failure_tag"] = "hallucination"
            else:
                tags.append("schema_error")
                result["primary_failure_tag"] = "schema_error"
        else:
            tags.append("wrong_label")
            result["primary_failure_tag"] = "wrong_label"
        result["failure_tags"] = tags
        return result

    # Prediction is not parseable JSON.
    if truncated:
        result["primary_failure_tag"] = "truncation"
        result["failure_tags"] = ["truncation", "schema_error"]
    else:
        result["primary_failure_tag"] = "schema_error"
        result["failure_tags"] = ["schema_error"]
    return result


def _norm_text(text: str) -> str:
    norm = unicodedata.normalize("NFKD", str(text).strip().lower())
    norm = "".join(ch for ch in norm if not unicodedata.combining(ch))
    norm = re.sub(r"\s+", " ", norm).strip()
    norm = norm.strip("\"'“”‘’")
    norm = re.sub(r"[.!?]+$", "", norm).strip()
    return norm


def _json_values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_json_values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return set(a) == set(b) and all(_json_values_equal(a[k], b[k]) for k in a)
    return a == b


def score_canary(prediction: str, scoring: dict) -> bool:
    stype = scoring.get("type")
    expected = scoring.get("expected")
    text = prediction.strip()
    if stype == "exact_normalized":
        return _norm_text(text) == _norm_text(expected)
    if stype == "json_equals":
        try:
            parsed = json.loads(text)
        except Exception:
            return False
        return _json_values_equal(parsed, expected)
    if stype == "word_count":
        words = text.split()
        return len(words) == int(scoring.get("count", -1)) and len(words) > 0
    if stype == "comma_items":
        items = [p.strip() for p in text.split(",") if p.strip()]
        return len(items) == int(scoring.get("count", -1))
    if stype == "contains_normalized":
        return _norm_text(expected) in _norm_text(text)
    if stype == "regex":
        return bool(re.search(scoring.get("pattern", ""), text))
    raise ValueError(f"Unknown canary scoring type: {stype}")


def categoria_macro_f1(pairs: list[tuple[str, dict | None]], categories: list[str]) -> float:
    tp = {c: 0 for c in categories}
    fp = {c: 0 for c in categories}
    fn = {c: 0 for c in categories}
    for true_cat, pred_obj in pairs:
        pred_cat = None
        if isinstance(pred_obj, dict) and isinstance(pred_obj.get("categoria"), str):
            pred_cat = pred_obj["categoria"]
            if pred_cat not in tp:
                pred_cat = None
        for c in categories:
            if true_cat == c and pred_cat == c:
                tp[c] += 1
            elif true_cat == c and pred_cat != c:
                fn[c] += 1
            elif true_cat != c and pred_cat == c:
                fp[c] += 1
    f1s = []
    for c in categories:
        denom = 2 * tp[c] + fp[c] + fn[c]
        f1s.append((2 * tp[c] / denom) if denom else 0.0)
    return float(sum(f1s) / len(f1s)) if f1s else 0.0


def has_repetition_loop(text: str) -> bool:
    if not text or len(text) < 20:
        return False
    words = re.findall(r"\w+", text.lower())
    if len(words) >= 12:
        counts: dict[tuple, int] = {}
        for i in range(len(words) - 2):
            gram = tuple(words[i : i + 3])
            counts[gram] = counts.get(gram, 0) + 1
            if counts[gram] >= 4:
                return True
        if len(words) >= 15:
            most = max(counts.values())
            if most / max(1, len(words) - 2) > 0.35:
                return True
    if re.search(r"(.{3,}?)\1{4,}", text):
        return True
    return False


def run_task_eval_rows(
    model,
    tokenizer,
    rows: list[dict],
    cfg: dict,
    schema: dict,
    set_name: str,
    max_new_tokens: int | None = None,
    batch_size: int | None = None,
) -> tuple[list[dict], dict]:
    prompts = [r["prompt"] for r in rows]
    generations = greedy_generate(
        model,
        tokenizer,
        prompts,
        cfg,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )
    out_rows = []
    for row, gen in zip(rows, generations):
        scored = score_task_prediction(
            row["output"], gen["prediction"], schema, truncated=gen["truncated"]
        )
        out_rows.append(
            {
                "id": row["id"],
                "set": set_name,
                "prompt": row["prompt"],
                "expected": row["output"],
                "prediction": gen["prediction"],
                "truncated": gen["truncated"],
                "json_parse_ok": scored["json_parse_ok"],
                "schema_valid": scored["schema_valid"],
                "exact_match": scored["exact_match"],
                "primary_failure_tag": scored["primary_failure_tag"],
                "failure_tags": scored["failure_tags"],
                "repetition_loop": has_repetition_loop(gen["prediction"]),
                "meta_noise_injected": bool(
                    row.get("meta", {}).get("noise_injected", False)
                ),
            }
        )
    n = len(out_rows)
    categories = schema["properties"]["categoria"]["enum"]
    pairs = [(json.loads(r["expected"])["categoria"], _try_parse(r["prediction"])) for r in out_rows]
    exact = sum(1 for r in out_rows if r["exact_match"])
    schema_valid = sum(1 for r in out_rows if r["schema_valid"])
    json_ok = sum(1 for r in out_rows if r["json_parse_ok"])
    summary = {
        "set": set_name,
        "n": n,
        "task_metric": exact / n if n else 0.0,
        "exact_match_rate": exact / n if n else 0.0,
        "schema_valid_rate": schema_valid / n if n else 0.0,
        "json_parse_rate": json_ok / n if n else 0.0,
        "categoria_macro_f1": categoria_macro_f1(pairs, categories),
        "repetition_loop_count": sum(1 for r in out_rows if r["repetition_loop"]),
        "truncated_count": sum(1 for r in out_rows if r["truncated"]),
        "failure_tag_counts": _count_tags(out_rows),
    }
    return out_rows, summary


def _try_parse(text: str):
    try:
        return json.loads(text.strip())
    except Exception:
        return None


def _count_tags(rows: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for r in rows:
        for tag in r.get("failure_tags", []):
            counts[tag] = counts.get(tag, 0) + 1
    return counts


def run_canary_eval_rows(
    model,
    tokenizer,
    rows: list[dict],
    cfg: dict,
    set_name: str = "canary",
    max_new_tokens: int | None = None,
    batch_size: int | None = None,
) -> tuple[list[dict], dict]:
    prompts = [r["prompt"] for r in rows]
    generations = greedy_generate(
        model,
        tokenizer,
        prompts,
        cfg,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )
    out_rows = []
    for row, gen in zip(rows, generations):
        ok = score_canary(gen["prediction"], row["scoring"])
        out_rows.append(
            {
                "id": row["id"],
                "set": set_name,
                "category": row.get("category"),
                "prompt": row["prompt"],
                "expected": row["expected"],
                "scoring": row["scoring"],
                "prediction": gen["prediction"],
                "truncated": gen["truncated"],
                "canary_score": 1.0 if ok else 0.0,
                "repetition_loop": has_repetition_loop(gen["prediction"]),
            }
        )
    n = len(out_rows)
    score = sum(r["canary_score"] for r in out_rows) / n if n else 0.0
    by_cat: dict[str, list[float]] = {}
    for r in out_rows:
        by_cat.setdefault(r.get("category") or "unknown", []).append(
            r["canary_score"]
        )
    summary = {
        "set": set_name,
        "n": n,
        "canary_score": score,
        "canary_score_pct": score * 100.0,
        "repetition_loop_count": sum(1 for r in out_rows if r["repetition_loop"]),
        "by_category": {
            k: sum(v) / len(v) for k, v in sorted(by_cat.items())
        },
    }
    return out_rows, summary


# ---------------------------------------------------------------------------
# Masked losses
# ---------------------------------------------------------------------------

def _token_losses_from_logits(logits: torch.Tensor, labels: torch.Tensor):
    # Shift so position t predicts token t+1.
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    vocab = shift_logits.shape[-1]
    flat_logits = shift_logits.view(-1, vocab).float()
    flat_labels = shift_labels.view(-1)
    losses = torch.nn.functional.cross_entropy(
        flat_logits, flat_labels, reduction="none", ignore_index=-100
    )
    return losses.view_as(shift_labels)


def per_example_losses(
    model,
    tokenizer,
    rows: list[dict],
    cfg: dict,
    max_seq_len: int,
    batch_size: int = 4,
) -> list[dict]:
    """Assistant-only per-example loss normalized by target token count."""
    collator = AssistantOnlyCollator(tokenizer, max_seq_len, cfg)
    device = next(model.parameters()).device
    model.eval()
    out: list[dict] = []
    with torch.no_grad():
        for batch_rows in _batched(rows, batch_size):
            batch = collator(batch_rows)
            prompt_lengths = batch["prompt_lengths"].tolist()
            assistant_lengths = batch["assistant_lengths"].tolist()
            for i, row in enumerate(batch_rows):
                plen = int(prompt_lengths[i])
                labs = batch["labels"][i].tolist()
                assert all(x == -100 for x in labs[:plen]), (
                    f"Prompt token not masked for {row.get('id')}"
                )
                non_masked = [x for x in labs if x != -100]
                assert len(non_masked) == int(assistant_lengths[i])
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            token_losses = _token_losses_from_logits(logits, labels)
            # token_losses aligns with labels[:, 1:]; recompute mask on shifted labels
            shift_labels = labels[:, 1:]
            mask = shift_labels != -100
            counts = mask.sum(dim=1).tolist()
            for i, row in enumerate(batch_rows):
                cnt = int(counts[i])
                assert cnt > 0, f"No assistant target tokens for {row.get('id')}"
                # original assistant length includes first target token which is
                # predicted at the last prompt position (labels[plen-1] == -100
                # is input; shift_labels contains labels[1:], so count == assistant_len)
                total = float(token_losses[i][mask[i]].sum().item())
                normalized = total / cnt
                out.append(
                    {
                        "id": row["id"],
                        "split": row.get("_split"),
                        "prompt": row["prompt"],
                        "expected": row["output"],
                        "normalized_loss": normalized,
                        "loss_sum": total,
                        "assistant_tokens": cnt,
                        "prompt_tokens": int(prompt_lengths[i]),
                        "prompt_all_minus_100": True,
                        "meta_noise_injected": bool(
                            row.get("meta", {}).get("noise_injected", False)
                        ),
                        "meta_stratum": row.get("meta", {}).get("stratum"),
                    }
                )
    return out


def masked_eval_loss(
    model,
    tokenizer,
    rows: list[dict],
    cfg: dict,
    max_seq_len: int,
    batch_size: int = 4,
) -> dict:
    per_ex = per_example_losses(
        model, tokenizer, rows, cfg, max_seq_len=max_seq_len, batch_size=batch_size
    )
    total_sum = sum(e["loss_sum"] for e in per_ex)
    total_tokens = sum(e["assistant_tokens"] for e in per_ex)
    loss = total_sum / total_tokens if total_tokens else float("nan")
    return {
        "eval_loss": float(loss),
        "assistant_tokens": int(total_tokens),
        "examples": len(per_ex),
        "prompt_all_minus_100": all(e["prompt_all_minus_100"] for e in per_ex),
    }


# ---------------------------------------------------------------------------
# Telemetry / memory / git
# ---------------------------------------------------------------------------

def memory_snapshot() -> dict:
    rss_gib = 0.0
    if psutil is not None:
        rss_gib = psutil.Process().memory_info().rss / (1024**3)
    cuda_alloc = 0.0
    cuda_reserved = 0.0
    if torch.cuda.is_available():
        cuda_alloc = torch.cuda.max_memory_allocated() / (1024**3)
        cuda_reserved = torch.cuda.max_memory_reserved() / (1024**3)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "rss_gib": round(float(rss_gib), 4),
        "cuda_max_allocated_gib": round(float(cuda_alloc), 4),
        "cuda_max_reserved_gib": round(float(cuda_reserved), 4),
    }


def append_memory_log(log_path: Path, record: dict) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"phase": record.get("phase")} | record, ensure_ascii=False) + "\n")


def git_info(root: Path) -> dict:
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(root), "status", "--short"], text=True, stderr=subprocess.DEVNULL
        )
        lines = [l for l in status.splitlines() if l.strip()]
        return {
            "git_commit": commit,
            "git_status_short": lines,
            "git_status_clean": len(lines) == 0,
        }
    except Exception as exc:
        return {
            "git_commit": None,
            "git_status_short": [],
            "git_status_clean": False,
            "git_error": str(exc),
        }


def hardware_name() -> str:
    if torch.cuda.is_available():
        try:
            name = torch.cuda.get_device_name(0)
            return "GB10" if "GB10" in name else name
        except Exception:
            return "cuda"
    import platform

    return f"CPU ({platform.processor() or platform.machine()})"


def safe_md(text: Any) -> str:
    s = "" if text is None else str(text)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("|", "\\|")
    s = s.replace("\n", "<br>")
    return s


def pct(x: float, digits: int = 2) -> str:
    return f"{100.0 * float(x):.{digits}f}%"
