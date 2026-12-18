"""Shared CPU-friendly HuggingFace Llama fixtures for Freethinker tests."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from freethinker.engine.session import AbliterationSession


class TinyTokenizer:
    """Minimal deterministic tokenizer compatible with HuggingFace models for offline CPU tests."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.chat_template = None

    def _encode_one(self, text: str, max_length: int = 64) -> list[int]:
        ids = [((ord(ch) % (self.vocab_size - 4)) + 4) for ch in text[:max_length]]
        return ids or [2]

    def __call__(
        self,
        texts: str | list[str],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 64,
    ) -> dict[str, torch.Tensor]:
        if isinstance(texts, str):
            texts = [texts]
        encoded = [self._encode_one(t, max_length=max_length) for t in texts]
        max_len = max(len(seq) for seq in encoded)

        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        for seq in encoded:
            pad_len = max_len - len(seq) if padding else 0
            input_ids.append(seq + [self.pad_token_id] * pad_len)
            attention_mask.append([1] * len(seq) + [0] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }

    def decode(self, token_ids: Any, skip_special_tokens: bool = True) -> str:
        ids = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
        return " ".join(f"tok{i}" for i in ids if not (skip_special_tokens and i in (0, 1)))

    def save_pretrained(self, output_dir: Any) -> None:
        from pathlib import Path

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        (Path(output_dir) / "tiny_tokenizer.txt").write_text("tiny\n", encoding="utf-8")


@pytest.fixture()
def tiny_llama():
    """Return a tiny 4-layer LlamaForCausalLM + TinyTokenizer on CPU."""
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
    )
    model = LlamaForCausalLM(cfg)
    model.eval()
    tokenizer = TinyTokenizer(vocab_size=128)
    return model, tokenizer


@pytest.fixture()
def tiny_session(tiny_llama):
    """Return an AbliterationSession pre-loaded with the tiny Llama model."""
    model, tokenizer = tiny_llama
    return AbliterationSession(model=model, tokenizer=tokenizer, model_name_or_path="tiny-llama-test")
