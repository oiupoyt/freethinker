"""Typed tool schemas and dispatcher wrapping AbliterationSession."""

from __future__ import annotations

from typing import Any

from freethinker.engine.session import AbliterationSession

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_session_status",
            "description": "Get the current state of the abliteration lab session (loaded model, directions, active ablation, trial count).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_model",
            "description": "Load a HuggingFace causal language model and tokenizer into the session.",
            "parameters": {
                "type": "object",
                "properties": {
                    "model_name_or_path": {
                        "type": "string",
                        "description": "HuggingFace repo ID or local path (e.g. 'Qwen/Qwen2.5-0.5B-Instruct').",
                    },
                    "dtype": {
                        "type": "string",
                        "enum": ["auto", "float16", "bfloat16", "float32"],
                        "description": "Torch dtype for loading weights.",
                    },
                },
                "required": ["model_name_or_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_architecture",
            "description": "Inspect the loaded model's transformer layers and residual-stream writer matrices (o_proj, down_proj, MoE experts).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extract_directions",
            "description": "Run contrastive prompt pairs through the model to extract per-layer unit direction vectors and separation diagnostics.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_prompts": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Prompts exhibiting the target behavior (e.g., refused or sycophantic prompts). Uses defaults if omitted.",
                    },
                    "baseline_prompts": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Contrasting benign/neutral prompts. Uses defaults if omitted.",
                    },
                    "batch_size": {
                        "type": "integer",
                        "description": "Batch size for forward-hook activation collection.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_ablation",
            "description": "Apply reversible Heretic-style directional orthogonalization to the model's residual-stream writer weights.",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction_index": {
                        "description": "Either 'per_layer' or a float layer index (e.g. 14.5) for linear interpolation.",
                    },
                    "max_weight": {"type": "number", "description": "Peak ablation strength (typically 0.5 to 1.5)."},
                    "max_weight_position": {"type": "number", "description": "Normalized peak layer position in [0.0, 1.0]."},
                    "min_weight": {"type": "number", "description": "Baseline ablation strength outside the kernel."},
                    "min_weight_distance": {"type": "number", "description": "Normalized kernel half-width in [0.1, 1.0]."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "restore_base_weights",
            "description": "Restore the model's original unmodified base weights, undoing any active reversible ablation.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_model",
            "description": "Evaluate the current model state for refusal_rate on eval prompts and KL divergence against the base model.",
            "parameters": {
                "type": "object",
                "properties": {
                    "eval_prompts": {"type": "array", "items": {"type": "string"}},
                    "reference_prompts": {"type": "array", "items": {"type": "string"}},
                    "max_new_tokens": {"type": "integer"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "optimize_ablation",
            "description": "Run Optuna TPE multi-objective search to minimize refusal_rate + kl_weight * kl_divergence and apply the best configuration.",
            "parameters": {
                "type": "object",
                "properties": {
                    "n_trials": {"type": "integer", "description": "Number of Optuna TPE trials to run."},
                    "kl_weight": {"type": "number", "description": "Trade-off weight for KL divergence penalty."},
                    "eval_prompts": {"type": "array", "items": {"type": "string"}},
                    "reference_prompts": {"type": "array", "items": {"type": "string"}},
                    "max_new_tokens": {"type": "integer"},
                    "apply_best": {"type": "boolean"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_outputs",
            "description": "Generate side-by-side completions from the original base weights vs. the current ablated weights.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompts": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Prompts to compare base vs. ablated responses on.",
                    },
                    "max_new_tokens": {"type": "integer"},
                },
                "required": ["prompts"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_model",
            "description": "Save the currently modified model and tokenizer to a local directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "output_dir": {"type": "string", "description": "Destination directory path."},
                },
                "required": ["output_dir"],
            },
        },
    },
]


class ToolDispatcher:
    """Dispatches LLM/MCP tool calls to an AbliterationSession."""

    def __init__(self, session: AbliterationSession) -> None:
        self.session = session

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments or {}
        try:
            if name == "get_session_status":
                return self.session.status()
            if name == "load_model":
                report = self.session.load_model(
                    model_name_or_path=args["model_name_or_path"],
                    dtype=args.get("dtype", "auto"),
                )
                return report.to_dict()
            if name == "inspect_architecture":
                return self.session.inspect().to_dict()
            if name == "extract_directions":
                report = self.session.extract_directions(
                    target_prompts=args.get("target_prompts"),
                    baseline_prompts=args.get("baseline_prompts"),
                    batch_size=int(args.get("batch_size", 4)),
                )
                return report.to_dict()
            if name == "apply_ablation":
                return self.session.apply_ablation(
                    direction_index=args.get("direction_index", "per_layer"),
                    max_weight=float(args.get("max_weight", 1.0)),
                    max_weight_position=float(args.get("max_weight_position", 0.5)),
                    min_weight=float(args.get("min_weight", 0.0)),
                    min_weight_distance=float(args.get("min_weight_distance", 0.4)),
                )
            if name == "restore_base_weights":
                restored = self.session.restore_base_weights()
                return {"restored": restored}
            if name == "evaluate_model":
                ev = self.session.evaluate(
                    eval_prompts=args.get("eval_prompts"),
                    reference_prompts=args.get("reference_prompts"),
                    max_new_tokens=int(args.get("max_new_tokens", 48)),
                )
                return ev.to_dict()
            if name == "optimize_ablation":
                res = self.session.optimize(
                    n_trials=int(args.get("n_trials", 10)),
                    kl_weight=float(args.get("kl_weight", 1.0)),
                    eval_prompts=args.get("eval_prompts"),
                    reference_prompts=args.get("reference_prompts"),
                    max_new_tokens=int(args.get("max_new_tokens", 32)),
                    apply_best=bool(args.get("apply_best", True)),
                )
                return res.to_dict()
            if name == "compare_outputs":
                comps = self.session.compare_outputs(
                    prompts=args["prompts"],
                    max_new_tokens=int(args.get("max_new_tokens", 48)),
                )
                return {"comparisons": comps}
            if name == "save_model":
                saved_path = self.session.save_model(args["output_dir"])
                return {"saved_to": saved_path}
            return {"error": f"Unknown tool: {name}"}
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}
