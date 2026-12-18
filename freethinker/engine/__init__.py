"""Core PyTorch / HuggingFace abliteration engine."""

from freethinker.engine.inspector import ModelArchitectureReport, inspect_model, get_transformer_layers, get_writer_modules
from freethinker.engine.activations import ActivationReport, extract_directions
from freethinker.engine.orthogonalize import AblationConfig, LayerWeightKernel, AblationHandle, apply_ablation
from freethinker.engine.evaluate import EvaluationResult, evaluate_model, compute_kl_divergence
from freethinker.engine.optimizer import OptimizationResult, TrialRecord, optimize_ablation
from freethinker.engine.session import AbliterationSession

__all__ = [
    "ModelArchitectureReport",
    "inspect_model",
    "get_transformer_layers",
    "get_writer_modules",
    "ActivationReport",
    "extract_directions",
    "AblationConfig",
    "LayerWeightKernel",
    "AblationHandle",
    "apply_ablation",
    "EvaluationResult",
    "evaluate_model",
    "compute_kl_divergence",
    "OptimizationResult",
    "TrialRecord",
    "optimize_ablation",
    "AbliterationSession",
]
