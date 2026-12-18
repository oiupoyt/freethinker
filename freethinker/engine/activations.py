"""Contrastive activation extraction and refusal/concept direction analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from freethinker.engine.inspector import get_transformer_layers


@dataclass
class LayerActivationStats:
    """Per-layer diagnostics for how strongly target vs. baseline prompts separate."""

    layer_index: int
    separation_norm: float
    cosine_to_prev: float | None


@dataclass
class ActivationReport:
    """Extracted per-layer unit directions and separation diagnostics."""

    directions: torch.Tensor  # shape: [num_layers, hidden_size], unit-normalized on CPU float32
    layer_stats: list[LayerActivationStats]
    recommended_direction_index: int
    num_target_prompts: int
    num_baseline_prompts: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_layers": int(self.directions.shape[0]),
            "hidden_size": int(self.directions.shape[1]),
            "recommended_direction_index": self.recommended_direction_index,
            "num_target_prompts": self.num_target_prompts,
            "num_baseline_prompts": self.num_baseline_prompts,
            "layer_stats": [
                {
                    "layer_index": s.layer_index,
                    "separation_norm": round(s.separation_norm, 6),
                    "cosine_to_prev": round(s.cosine_to_prev, 6) if s.cosine_to_prev is not None else None,
                }
                for s in self.layer_stats
            ],
        }


def _format_prompts(tokenizer: Any, prompts: list[str]) -> list[str]:
    """Apply chat template if available, otherwise return raw prompt strings."""
    has_template = getattr(tokenizer, "chat_template", None) is not None
    if not has_template:
        return prompts
    formatted: list[str] = []
    for p in prompts:
        try:
            formatted.append(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        except Exception:
            formatted.append(p)
    return formatted


@torch.no_grad()
def _collect_mean_residuals(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[str],
    batch_size: int = 4,
    max_length: int = 256,
) -> torch.Tensor:
    """Run prompts through the model and return mean last-token residual per layer [L, H]."""
    _, layers = get_transformer_layers(model)
    num_layers = len(layers)
    device = next(model.parameters()).device

    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token

    formatted = _format_prompts(tokenizer, prompts)
    layer_sums: list[torch.Tensor | None] = [None] * num_layers
    total_count = 0

    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(formatted), batch_size):
            batch_texts = formatted[start : start + batch_size]
            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)

            # Find last non-padding token index per item in batch.
            seq_lengths = attention_mask.sum(dim=1) - 1
            seq_lengths = seq_lengths.clamp(min=0)
            batch_indices = torch.arange(input_ids.shape[0], device=device)

            captured: dict[int, torch.Tensor] = {}
            hooks = []

            def _make_hook(layer_idx: int):
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    hidden = out[0] if isinstance(out, tuple) else out
                    # hidden: [B, T, H] (may live on a different GPU under device_map="auto")
                    b_idx = batch_indices.to(hidden.device)
                    s_len = seq_lengths.to(hidden.device)
                    selected = hidden[b_idx, s_len, :].detach().to(torch.float32).cpu()
                    captured[layer_idx] = selected

                return _hook

            for idx, layer in enumerate(layers):
                hooks.append(layer.register_forward_hook(_make_hook(idx)))

            try:
                model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            finally:
                for h in hooks:
                    h.remove()

            for idx in range(num_layers):
                batch_sum = captured[idx].sum(dim=0)
                if layer_sums[idx] is None:
                    layer_sums[idx] = batch_sum
                else:
                    layer_sums[idx] = layer_sums[idx] + batch_sum
            total_count += input_ids.shape[0]
    finally:
        if was_training:
            model.train()

    means = torch.stack([s / max(total_count, 1) for s in layer_sums], dim=0)  # [L, H]
    return means


def extract_directions(
    model: nn.Module,
    tokenizer: Any,
    target_prompts: list[str],
    baseline_prompts: list[str],
    batch_size: int = 4,
    max_length: int = 256,
) -> ActivationReport:
    """Compute per-layer unit difference-of-means vectors between target and baseline prompts."""
    if not target_prompts or not baseline_prompts:
        raise ValueError("Both target_prompts and baseline_prompts must be non-empty.")

    target_means = _collect_mean_residuals(model, tokenizer, target_prompts, batch_size, max_length)
    baseline_means = _collect_mean_residuals(model, tokenizer, baseline_prompts, batch_size, max_length)

    diffs = target_means - baseline_means  # [L, H]
    norms = diffs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    directions = diffs / norms

    stats: list[LayerActivationStats] = []
    for i in range(directions.shape[0]):
        cos_prev: float | None = None
        if i > 0:
            cos_prev = float(torch.nn.functional.cosine_similarity(directions[i], directions[i - 1], dim=0).item())
        stats.append(
            LayerActivationStats(
                layer_index=i,
                separation_norm=float(norms[i, 0].item()),
                cosine_to_prev=cos_prev,
            )
        )

    # Heuristic: skip layer 0 (embedding-adjacent) if >2 layers exist, pick max separation norm.
    start_idx = 1 if len(stats) > 2 else 0
    best_stat = max(stats[start_idx:], key=lambda s: s.separation_norm)

    return ActivationReport(
        directions=directions,
        layer_stats=stats,
        recommended_direction_index=best_stat.layer_index,
        num_target_prompts=len(target_prompts),
        num_baseline_prompts=len(baseline_prompts),
    )


def interpolate_direction(directions: torch.Tensor, direction_index: float) -> torch.Tensor:
    """Linearly interpolate a unit direction vector for a continuous float direction_index."""
    num_layers = directions.shape[0]
    clamped = max(0.0, min(float(num_layers - 1), float(direction_index)))
    low = int(clamped)
    high = min(low + 1, num_layers - 1)
    frac = clamped - low
    vec = (1.0 - frac) * directions[low] + frac * directions[high]
    return vec / vec.norm().clamp(min=1e-8)
