"""Layer-wise ablation kernels and reversible weight orthogonalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from freethinker.engine.activations import interpolate_direction
from freethinker.engine.inspector import get_transformer_layers, get_writer_modules


@dataclass
class LayerWeightKernel:
    """Heretic-style parameterized ablation strength curve across transformer layers."""

    max_weight: float = 1.0
    max_weight_position: float = 0.5  # Normalized [0, 1] layer position of peak ablation
    min_weight: float = 0.0
    min_weight_distance: float = 0.4  # Normalized half-width over which weight decays to min_weight

    def compute_weights(self, num_layers: int) -> list[float]:
        """Compute per-layer ablation strength alpha_l in [min_weight, max_weight]."""
        if num_layers <= 1:
            return [float(self.max_weight)] * num_layers

        peak_pos = max(0.0, min(1.0, self.max_weight_position)) * (num_layers - 1)
        radius = max(1e-6, self.min_weight_distance * (num_layers - 1))

        weights: list[float] = []
        for idx in range(num_layers):
            dist = abs(idx - peak_pos)
            if dist >= radius:
                alpha = self.min_weight
            else:
                # Smooth cosine bell from max_weight at peak_pos to min_weight at radius.
                t = dist / radius
                import math

                bell = 0.5 * (1.0 + math.cos(math.pi * t))
                alpha = self.min_weight + (self.max_weight - self.min_weight) * bell
            weights.append(float(alpha))
        return weights


@dataclass
class AblationConfig:
    """Configuration for a directional orthogonalization pass."""

    direction_index: float | str = "per_layer"  # float (interpolated) or "per_layer"
    kernel: LayerWeightKernel = field(default_factory=LayerWeightKernel)
    target_kinds: tuple[str, ...] = ("attention", "mlp", "moe_expert")

    def to_dict(self) -> dict[str, Any]:
        return {
            "direction_index": self.direction_index,
            "max_weight": self.kernel.max_weight,
            "max_weight_position": self.kernel.max_weight_position,
            "min_weight": self.kernel.min_weight,
            "min_weight_distance": self.kernel.min_weight_distance,
            "target_kinds": list(self.target_kinds),
        }


class AblationHandle:
    """Reversible handle holding original weights so trials can be cleanly rolled back."""

    def __init__(self, backups: list[tuple[nn.Module, torch.Tensor]], layer_alphas: list[float]) -> None:
        self._backups = backups
        self.layer_alphas = layer_alphas
        self.restored = False

    @torch.no_grad()
    def restore(self) -> None:
        """Restore all modified weight tensors to their exact pre-ablation values."""
        if self.restored:
            return
        for mod, orig_cpu in self._backups:
            mod.weight.data.copy_(orig_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype))
        self.restored = True

    def commit(self) -> None:
        """Drop saved backups to free memory and keep the abliterated weights."""
        self._backups.clear()
        self.restored = False


@torch.no_grad()
def apply_ablation(
    model: nn.Module,
    directions: torch.Tensor,
    config: AblationConfig,
    reversible: bool = True,
) -> AblationHandle:
    """Orthogonalize residual-stream writer weights against the target direction(s).

    For standard Linear weights W [out_dim, in_dim]:
        W' = W - alpha * r @ (r^T @ W)
    For Conv1D weights W [in_dim, out_dim]:
        W' = W - alpha * (W @ r) @ r^T
    """
    _, layers = get_transformer_layers(model)
    num_layers = len(layers)
    hidden_size = int(directions.shape[1])

    alphas = config.kernel.compute_weights(num_layers)
    shared_dir: torch.Tensor | None = None
    if config.direction_index != "per_layer":
        shared_dir = interpolate_direction(directions, float(config.direction_index))

    backups: list[tuple[nn.Module, torch.Tensor]] = []

    for idx, layer in enumerate(layers):
        alpha = alphas[idx]
        if alpha == 0.0:
            continue

        r_cpu = directions[idx] if shared_dir is None else shared_dir
        writers = get_writer_modules(layer, idx, hidden_size=hidden_size)

        for info, mod in writers:
            if info.kind not in config.target_kinds:
                continue

            weight = mod.weight.data
            if reversible:
                backups.append((mod, weight.detach().cpu().clone()))

            r = r_cpu.to(device=weight.device, dtype=torch.float32)
            w_f32 = weight.to(torch.float32)

            if info.transposed:
                # Conv1D: [in_dim, hidden_size]
                proj = (w_f32 @ r.unsqueeze(1)) @ r.unsqueeze(0)
            else:
                # Linear: [hidden_size, in_dim]
                proj = r.unsqueeze(1) @ (r.unsqueeze(0) @ w_f32)

            weight.copy_((w_f32 - alpha * proj).to(dtype=weight.dtype))

    return AblationHandle(backups=backups, layer_alphas=alphas)
