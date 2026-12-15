#!/usr/bin/env python3
"""Unit tests for assistant-only loss masking (training collator + loss audit path)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import common as C  # noqa: E402


class CharStubTokenizer:
    """Deterministic char-level stub tokenizer with Qwen-like chat markers."""

    def __init__(self):
        self.chat_template = "stub-template"
        self.eos_token = "<|im_end|>"
        self.eos_token_id = 2
        self.pad_token = "<|endoftext|>"
        self.pad_token_id = 0
        self.unk_token = "<|unk|>"
        self.unk_token_id = 3

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    ):
        assert tokenize is False
        body = ""
        for msg in messages:
            body += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
        if add_generation_prompt:
            body += "<|im_start|>assistant\n"
        return body

    def convert_tokens_to_ids(self, token):
        if token == "<|im_end|>":
            return 2
        if token == "<|im_start|>":
            return 1
        if token == "<|endoftext|>":
            return 0
        if token == "<|unk|>":
            return 3
        return None

    def _encode(self, text):
        return [3 + (ord(ch) % 120) for ch in text]

    def __call__(self, text, add_special_tokens=False, **kwargs):
        if isinstance(text, list):
            return {"input_ids": [self._encode(t) for t in text]}
        return SimpleNamespace(input_ids=self._encode(text))


class TestAssistantOnlyMasking(unittest.TestCase):
    def setUp(self):
        self.tok = CharStubTokenizer()
        self.cfg = {"model": {"enable_thinking": False}}
        self.rows = [
            {
                "id": "t1",
                "prompt": "Clasifica el reporte: error de red.",
                "output": '{"categoria": "red", "severidad": "baja"}',
                "meta": {"noise_injected": False},
            },
            {
                "id": "t2",
                "prompt": "Clasifica el reporte: fallo de autenticación con sesiones inválidas.",
                "output": '{"categoria": "autenticacion", "severidad": "media"}',
                "meta": {"noise_injected": True},
            },
        ]

    def test_encode_example_masks_every_prompt_token(self):
        enc = C.encode_example(self.tok, self.rows[0]["prompt"], self.rows[0]["output"], 256, self.cfg)
        plen = enc["prompt_len"]
        self.assertGreater(plen, 0)
        self.assertTrue(all(x == -100 for x in enc["labels"][:plen]))
        self.assertTrue(all(x != -100 for x in enc["labels"][plen:]))
        self.assertEqual(enc["labels"][plen:], enc["assistant_target_ids"])
        self.assertEqual(enc["assistant_target_ids"][-1], self.tok.eos_token_id)
        self.assertEqual(len(enc["assistant_target_ids"]), len(self.rows[0]["output"]) + 1)
        info = C.assert_prompt_masked(enc)
        self.assertTrue(info["passed"])
        self.assertEqual(info["prompt_tokens"], plen)
        self.assertEqual(info["assistant_tokens"], enc["assistant_len"])

    def test_training_collator_masks_prompt_and_padding(self):
        collator = C.AssistantOnlyCollator(self.tok, 256, self.cfg)
        batch = collator(self.rows)
        self.assertEqual(batch["labels"].shape, batch["input_ids"].shape)
        for i in range(len(self.rows)):
            plen = int(batch["prompt_lengths"][i])
            alen = int(batch["assistant_lengths"][i])
            self.assertTrue(torch.all(batch["labels"][i, :plen] == -100))
            self.assertEqual(int((batch["labels"][i] != -100).sum()), alen)
            # Padding positions have attention_mask 0 and labels -100.
            pad_positions = batch["attention_mask"][i] == 0
            self.assertTrue(torch.all(batch["labels"][i][pad_positions] == -100))
            # Non-ignored labels are all after the prompt and equal assistant targets.
            non_masked = batch["labels"][i][batch["labels"][i] != -100].tolist()
            self.assertEqual(non_masked, batch["input_ids"][i, plen : plen + alen].tolist())
        # Tampering prompt label must be caught by the assertion helper.
        enc = C.encode_example(self.tok, self.rows[0]["prompt"], self.rows[0]["output"], 256, self.cfg)
        enc["labels"][0] = enc["input_ids"][0]
        with self.assertRaises(AssertionError):
            C.assert_prompt_masked(enc, enc["prompt_len"])

    def test_loss_audit_uses_only_unmasked_assistant_tokens(self):
        torch.manual_seed(7)
        qcfg = Qwen3Config(
            vocab_size=128,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=512,
            rms_norm_eps=1e-6,
            tie_word_embeddings=False,
            bos_token_id=0,
            eos_token_id=2,
            pad_token_id=0,
        )
        model = Qwen3ForCausalLM(qcfg).eval()
        max_seq_len = 256
        audit = C.per_example_losses(
            model, self.tok, self.rows, self.cfg, max_seq_len=max_seq_len, batch_size=2
        )
        self.assertEqual(len(audit), 2)
        self.assertTrue(all(e["prompt_all_minus_100"] for e in audit))
        # Independent calculation: CE only over shifted labels != -100.
        collator = C.AssistantOnlyCollator(self.tok, max_seq_len, self.cfg)
        batch = collator(self.rows)
        with torch.no_grad():
            logits = model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
            ).logits
            shift_labels = batch["labels"][:, 1:].contiguous()
            ce = F.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, 128).float(),
                shift_labels.view(-1),
                reduction="none",
                ignore_index=-100,
            ).view_as(shift_labels)
        for i, entry in enumerate(audit):
            mask = shift_labels[i] != -100
            expected_count = int(mask.sum())
            expected_loss = float(ce[i][mask].sum().item() / expected_count)
            self.assertEqual(entry["assistant_tokens"], expected_count)
            self.assertAlmostEqual(entry["normalized_loss"], expected_loss, places=5)
            self.assertEqual(entry["prompt_tokens"], int(batch["prompt_lengths"][i]))
            self.assertGreater(entry["prompt_tokens"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
