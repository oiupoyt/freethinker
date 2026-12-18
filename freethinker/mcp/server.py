"""MCP (Model Context Protocol) server exposing Freethinker's abliteration engine tools."""

from __future__ import annotations

from typing import Any

from freethinker.engine.session import AbliterationSession
from freethinker.harness.tools import ToolDispatcher


def create_mcp_server(session: AbliterationSession | None = None):
    """Build an MCPServer instance backed by an AbliterationSession."""
    from mcp.server import MCPServer

    lab_session = session or AbliterationSession()
    dispatcher = ToolDispatcher(lab_session)
    mcp = MCPServer("freethinker")

    def get_session_status() -> dict[str, Any]:
        """Get the current state of the abliteration lab session."""
        return dispatcher.call("get_session_status")

    def load_model(model_name_or_path: str, dtype: str = "auto") -> dict[str, Any]:
        """Load a HuggingFace causal language model and tokenizer into the session."""
        return dispatcher.call("load_model", {"model_name_or_path": model_name_or_path, "dtype": dtype})

    def inspect_architecture() -> dict[str, Any]:
        """Inspect the loaded model's transformer layers and residual-stream writer matrices."""
        return dispatcher.call("inspect_architecture")

    def extract_directions(
        target_prompts: list[str] | None = None,
        baseline_prompts: list[str] | None = None,
        batch_size: int = 4,
    ) -> dict[str, Any]:
        """Extract per-layer unit direction vectors from contrastive prompt pairs."""
        return dispatcher.call(
            "extract_directions",
            {"target_prompts": target_prompts, "baseline_prompts": baseline_prompts, "batch_size": batch_size},
        )

    def apply_ablation(
        direction_index: float | str = "per_layer",
        max_weight: float = 1.0,
        max_weight_position: float = 0.5,
        min_weight: float = 0.0,
        min_weight_distance: float = 0.4,
    ) -> dict[str, Any]:
        """Apply reversible Heretic-style directional orthogonalization to residual-stream writers."""
        return dispatcher.call(
            "apply_ablation",
            {
                "direction_index": direction_index,
                "max_weight": max_weight,
                "max_weight_position": max_weight_position,
                "min_weight": min_weight,
                "min_weight_distance": min_weight_distance,
            },
        )

    def restore_base_weights() -> dict[str, Any]:
        """Restore the model's original unmodified base weights."""
        return dispatcher.call("restore_base_weights")

    def evaluate_model(
        eval_prompts: list[str] | None = None,
        reference_prompts: list[str] | None = None,
        max_new_tokens: int = 48,
    ) -> dict[str, Any]:
        """Evaluate refusal_rate and KL divergence against the base model."""
        return dispatcher.call(
            "evaluate_model",
            {"eval_prompts": eval_prompts, "reference_prompts": reference_prompts, "max_new_tokens": max_new_tokens},
        )

    def optimize_ablation(
        n_trials: int = 10,
        kl_weight: float = 1.0,
        eval_prompts: list[str] | None = None,
        reference_prompts: list[str] | None = None,
        max_new_tokens: int = 32,
        apply_best: bool = True,
    ) -> dict[str, Any]:
        """Run Optuna TPE search to minimize refusal_rate + kl_weight * kl_divergence."""
        return dispatcher.call(
            "optimize_ablation",
            {
                "n_trials": n_trials,
                "kl_weight": kl_weight,
                "eval_prompts": eval_prompts,
                "reference_prompts": reference_prompts,
                "max_new_tokens": max_new_tokens,
                "apply_best": apply_best,
            },
        )

    def compare_outputs(prompts: list[str], max_new_tokens: int = 48) -> dict[str, Any]:
        """Generate side-by-side completions from base vs. current ablated weights."""
        return dispatcher.call("compare_outputs", {"prompts": prompts, "max_new_tokens": max_new_tokens})

    def save_model(output_dir: str) -> dict[str, Any]:
        """Save the currently modified model and tokenizer to disk."""
        return dispatcher.call("save_model", {"output_dir": output_dir})

    for fn in (
        get_session_status,
        load_model,
        inspect_architecture,
        extract_directions,
        apply_ablation,
        restore_base_weights,
        evaluate_model,
        optimize_ablation,
        compare_outputs,
        save_model,
    ):
        mcp.add_tool(fn)

    return mcp


def run_mcp_stdio(session: AbliterationSession | None = None) -> None:
    """Start the Freethinker MCP server over stdio."""
    server = create_mcp_server(session)
    server.run(transport="stdio")
