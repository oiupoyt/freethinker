"""Model architecture inspection and residual-stream writer discovery."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch.nn as nn

# Common attribute paths for transformer block lists across HF architectures.
_LAYER_PATHS = (
    "model.layers",
    "model.language_model.layers",
    "transformer.h",
    "gpt_neox.layers",
    "model.decoder.layers",
    "decoder.layers",
    "layers",
)

# Projection names that write directly into the residual stream.
_ATTN_WRITER_NAMES = ("o_proj", "out_proj", "wo", "c_proj", "dense")
_MLP_WRITER_NAMES = ("down_proj", "w2", "fc2", "c_proj", "dense_4h_to_h")


@dataclass
class WriterModuleInfo:
    """Metadata for a single weight matrix that writes to the residual stream."""

    layer_index: int
    name: str
    kind: str  # "attention" | "mlp" | "moe_expert"
    shape: tuple[int, ...]
    transposed: bool = False  # True for Conv1D-style (GPT-2) where weight is [in, out]


@dataclass
class ModelArchitectureReport:
    """Structured summary of a target model's transformer & residual-writer layout."""

    model_name_or_path: str
    model_type: str
    num_layers: int
    hidden_size: int
    vocab_size: int
    layer_path: str
    is_moe: bool
    total_params: int
    writers_per_layer: list[list[WriterModuleInfo]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name_or_path": self.model_name_or_path,
            "model_type": self.model_type,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "vocab_size": self.vocab_size,
            "layer_path": self.layer_path,
            "is_moe": self.is_moe,
            "total_params": self.total_params,
            "writer_count": sum(len(w) for w in self.writers_per_layer),
            "sample_layer_0_writers": [
                {"name": w.name, "kind": w.kind, "shape": list(w.shape), "transposed": w.transposed}
                for w in (self.writers_per_layer[0] if self.writers_per_layer else [])
            ],
        }


def _resolve_attr_path(obj: Any, path: str) -> Any | None:
    cur = obj
    for part in path.split("."):
        cur = getattr(cur, part, None)
        if cur is None:
            return None
    return cur


def get_transformer_layers(model: nn.Module) -> tuple[str, nn.ModuleList]:
    """Locate the primary ModuleList of transformer blocks in a HF/PyTorch model."""
    for path in _LAYER_PATHS:
        candidate = _resolve_attr_path(model, path)
        if isinstance(candidate, nn.ModuleList) and len(candidate) > 0:
            return path, candidate

    # Fallback: pick the longest ModuleList in the module tree.
    best_path = ""
    best_list: nn.ModuleList | None = None
    for name, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) > 0:
            if best_list is None or len(module) > len(best_list):
                best_list = module
                best_path = name

    if best_list is None:
        raise ValueError("Could not locate transformer block ModuleList in model.")
    return best_path, best_list


def _is_conv1d_like(module: nn.Module) -> bool:
    """Detect HuggingFace Conv1D (used in GPT-2) whose weight shape is [in_features, out_features]."""
    return type(module).__name__ == "Conv1D"


def _classify_writer(rel_name: str) -> str | None:
    leaf = rel_name.split(".")[-1]
    lower = rel_name.lower()
    if "expert" in lower or "moe" in lower:
        if leaf in _MLP_WRITER_NAMES:
            return "moe_expert"
    if any(tok in lower for tok in ("attn", "attention", "self_attn")):
        if leaf in _ATTN_WRITER_NAMES:
            return "attention"
    if any(tok in lower for tok in ("mlp", "ffn", "feed_forward")):
        if leaf in _MLP_WRITER_NAMES:
            return "mlp"
    # Direct match if architecture uses flat naming inside block
    if leaf in ("o_proj", "out_proj", "wo"):
        return "attention"
    if leaf in ("down_proj", "w2", "fc2"):
        return "mlp"
    return None


def get_writer_modules(
    layer: nn.Module,
    layer_index: int,
    hidden_size: int | None = None,
) -> list[tuple[WriterModuleInfo, nn.Module]]:
    """Return all residual-stream writer modules inside a single transformer block."""
    writers: list[tuple[WriterModuleInfo, nn.Module]] = []
    for rel_name, mod in layer.named_modules():
        if not hasattr(mod, "weight") or mod.weight is None:
            continue
        kind = _classify_writer(rel_name)
        if kind is None:
            continue
        weight = mod.weight
        if weight.ndim != 2:
            continue
        transposed = _is_conv1d_like(mod)
        out_dim = weight.shape[1] if transposed else weight.shape[0]
        if hidden_size is not None and out_dim != hidden_size:
            continue
        info = WriterModuleInfo(
            layer_index=layer_index,
            name=rel_name,
            kind=kind,
            shape=tuple(weight.shape),
            transposed=transposed,
        )
        writers.append((info, mod))
    return writers


def inspect_model(model: nn.Module, model_name_or_path: str = "unknown") -> ModelArchitectureReport:
    """Inspect a HuggingFace/PyTorch causal LM and map its residual-stream writers."""
    config = getattr(model, "config", None)
    model_type = getattr(config, "model_type", type(model).__name__)
    hidden_size = int(
        getattr(config, "hidden_size", None)
        or getattr(config, "n_embd", None)
        or getattr(config, "d_model", 0)
    )
    vocab_size = int(getattr(config, "vocab_size", 0))

    layer_path, layers = get_transformer_layers(model)
    writers_per_layer: list[list[WriterModuleInfo]] = []
    is_moe = False
    for idx, layer in enumerate(layers):
        layer_writers = [info for info, _ in get_writer_modules(layer, idx, hidden_size or None)]
        if any(w.kind == "moe_expert" for w in layer_writers):
            is_moe = True
        writers_per_layer.append(layer_writers)

    total_params = sum(p.numel() for p in model.parameters())
    return ModelArchitectureReport(
        model_name_or_path=model_name_or_path,
        model_type=model_type,
        num_layers=len(layers),
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        layer_path=layer_path,
        is_moe=is_moe,
        total_params=total_params,
        writers_per_layer=writers_per_layer,
    )
