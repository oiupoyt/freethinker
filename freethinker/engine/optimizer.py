"""Optuna TPE hyperparameter optimization for layer-wise ablation kernels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import optuna
import torch
import torch.nn as nn

from freethinker.engine.evaluate import ReferenceCache, evaluate_model
from freethinker.engine.orthogonalize import AblationConfig, LayerWeightKernel, apply_ablation

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class TrialRecord:
    """Telemetry from a single Optuna ablation trial."""

    trial_number: int
    config: AblationConfig
    refusal_rate: float
    kl_divergence: float
    objective_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_number": self.trial_number,
            "config": self.config.to_dict(),
            "refusal_rate": round(self.refusal_rate, 6),
            "kl_divergence": round(self.kl_divergence, 6),
            "objective_score": round(self.objective_score, 6),
        }


@dataclass
class OptimizationResult:
    """Summary of an Optuna ablation study including Pareto-optimal trials."""

    trials: list[TrialRecord]
    best_trial: TrialRecord
    pareto_frontier: list[TrialRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_trials": len(self.trials),
            "best_trial": self.best_trial.to_dict(),
            "pareto_frontier": [t.to_dict() for t in self.pareto_frontier],
            "trials": [t.to_dict() for t in self.trials],
        }


def _compute_pareto_frontier(trials: list[TrialRecord]) -> list[TrialRecord]:
    """Return non-dominated trials minimizing both refusal_rate and kl_divergence."""
    frontier: list[TrialRecord] = []
    for candidate in trials:
        dominated = any(
            (other.refusal_rate <= candidate.refusal_rate and other.kl_divergence <= candidate.kl_divergence)
            and (other.refusal_rate < candidate.refusal_rate or other.kl_divergence < candidate.kl_divergence)
            for other in trials
        )
        if not dominated:
            frontier.append(candidate)
    frontier.sort(key=lambda t: (t.refusal_rate, t.kl_divergence))
    return frontier


def optimize_ablation(
    model: nn.Module,
    tokenizer: Any,
    directions: torch.Tensor,
    eval_prompts: list[str],
    reference_cache: ReferenceCache,
    n_trials: int = 12,
    kl_weight: float = 1.0,
    allow_per_layer: bool = True,
    max_new_tokens: int = 32,
    seed: int = 42,
    on_trial_complete: Callable[[TrialRecord], None] | None = None,
) -> OptimizationResult:
    """Run Optuna TPE search over ablation kernel & direction_index parameters."""
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1.")

    num_layers = int(directions.shape[0])
    records: list[TrialRecord] = []

    def _objective(trial: optuna.Trial) -> float:
        use_per_layer = False
        if allow_per_layer:
            use_per_layer = trial.suggest_categorical("use_per_layer", [True, False])

        if use_per_layer:
            direction_index: float | str = "per_layer"
        else:
            low = 0.0 if num_layers <= 2 else 0.5
            high = max(low, float(num_layers - 1))
            direction_index = trial.suggest_float("direction_index", low, high)

        kernel = LayerWeightKernel(
            max_weight=trial.suggest_float("max_weight", 0.3, 1.5),
            max_weight_position=trial.suggest_float("max_weight_position", 0.15, 0.85),
            min_weight=trial.suggest_float("min_weight", 0.0, 0.3),
            min_weight_distance=trial.suggest_float("min_weight_distance", 0.15, 0.75),
        )
        cfg = AblationConfig(direction_index=direction_index, kernel=kernel)

        handle = apply_ablation(model, directions, cfg, reversible=True)
        try:
            ev = evaluate_model(
                model,
                tokenizer,
                eval_prompts=eval_prompts,
                reference_cache=reference_cache,
                max_new_tokens=max_new_tokens,
            )
        finally:
            handle.restore()

        score = float(ev.refusal_rate + kl_weight * ev.kl_divergence)
        record = TrialRecord(
            trial_number=trial.number,
            config=cfg,
            refusal_rate=ev.refusal_rate,
            kl_divergence=ev.kl_divergence,
            objective_score=score,
        )
        records.append(record)
        if on_trial_complete is not None:
            on_trial_complete(record)
        return score

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(_objective, n_trials=n_trials)

    best = min(records, key=lambda r: r.objective_score)
    pareto = _compute_pareto_frontier(records)
    return OptimizationResult(trials=records, best_trial=best, pareto_frontier=pareto)
