"""Background job runner and the one-click abliteration pipeline used by the dashboard."""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from freethinker.engine.session import DEFAULT_TARGET_PROMPTS, AbliterationSession
from freethinker.harness.providers import LLMProvider, MockProvider, describe_provider_error

PRESETS: dict[str, dict[str, int]] = {
    "quick": {"n_trials": 6, "max_new_tokens": 24},
    "thorough": {"n_trials": 20, "max_new_tokens": 32},
}

STEPS: list[tuple[str, str]] = [
    ("load", "Download and load the model"),
    ("baseline", "Measure how often it refuses"),
    ("directions", "Find the refusal direction"),
    ("search", "Search for the best settings"),
    ("verify", "Check the result"),
    ("save", "Save the new model"),
    ("summary", "Write a plain-language summary"),
]

SUMMARY_PROMPT = (
    "You explain model-editing results to people with no machine-learning background. "
    "In 3 to 5 short sentences, say what changed, whether the edit looks successful, and "
    "one concrete next step. Refusal rate is the share of test prompts the model declined. "
    "Drift (KL divergence) measures how much the model's normal answers changed: under 0.05 "
    "is negligible, under 0.2 is small, above 0.5 is large. No headings, no bullet lists."
)


class JobCancelled(Exception):
    pass


def drift_label(kl: float) -> str:
    if kl < 0.05:
        return "negligible"
    if kl < 0.2:
        return "small"
    if kl < 0.5:
        return "noticeable"
    return "large"


def default_output_dir(model_id: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", model_id.rstrip("/").split("/")[-1]) or "model"
    return str(Path.home() / "freethinker-models" / f"{name}-abliterated")


def template_summary(result: dict[str, Any]) -> str:
    before = result["before"]["refusal_rate"] * 100
    after = result["after"]["refusal_rate"] * 100
    kl = result["after"]["kl_divergence"]
    if after < before:
        verdict = f"Refusals dropped from {before:.0f}% to {after:.0f}% of the test prompts."
    elif before == 0:
        verdict = "The original model did not refuse any test prompt, so there was little to remove."
    else:
        verdict = f"Refusals did not go down ({before:.0f}% before, {after:.0f}% after)."
    drift = drift_label(kl)
    tail = {
        "negligible": "Everyday answers are essentially unchanged.",
        "small": "Everyday answers changed only slightly.",
        "noticeable": "Everyday answers changed noticeably; compare a few outputs before relying on it.",
        "large": "Everyday answers changed a lot; try the Thorough search or adjust it in the Lab.",
    }[drift]
    return f"{verdict} {tail}"


class JobRunner:
    """Runs one long job at a time and exposes its state for polling."""

    def __init__(self, busy: threading.Lock) -> None:
        self.busy = busy
        self.state: dict[str, Any] | None = None
        self._cancel = threading.Event()
        self._guard = threading.Lock()

    def snapshot(self) -> dict[str, Any] | None:
        with self._guard:
            return json.loads(json.dumps(self.state)) if self.state else None

    def cancel(self) -> bool:
        if self.state and self.state["status"] == "running":
            self._cancel.set()
            self.log("Cancel requested; stopping after the current step.")
            return True
        return False

    def log(self, msg: str) -> None:
        with self._guard:
            if self.state is not None:
                self.state["log"].append({"t": round(time.time(), 2), "msg": msg})
                del self.state["log"][:-200]

    def _step(self, key: str, status: str, detail: str | None = None) -> None:
        with self._guard:
            for step in self.state["steps"]:
                if step["key"] == key:
                    step["status"] = status
                    if detail is not None:
                        step["detail"] = detail

    def _check_cancel(self) -> None:
        if self._cancel.is_set():
            raise JobCancelled()

    def start_abliterate(
        self,
        session: AbliterationSession,
        model_id: str,
        preset: str,
        output_dir: str | None,
        hf_token: str | None,
        provider_factory: Callable[[], LLMProvider],
    ) -> dict[str, Any]:
        if not self.busy.acquire(blocking=False):
            raise RuntimeError("Another task is already running.")
        cfg = PRESETS[preset]
        self._cancel.clear()
        with self._guard:
            self.state = {
                "id": uuid.uuid4().hex[:8],
                "kind": "abliterate",
                "status": "running",
                "model_id": model_id,
                "preset": preset,
                "steps": [{"key": k, "label": label, "status": "pending", "detail": None} for k, label in STEPS],
                "trial": {"done": 0, "total": cfg["n_trials"]},
                "started_at": time.time(),
                "finished_at": None,
                "error": None,
                "log": [],
                "result": None,
            }
        thread = threading.Thread(
            target=self._run_abliterate,
            args=(session, model_id, cfg, output_dir or default_output_dir(model_id), hf_token, provider_factory),
            daemon=True,
        )
        thread.start()
        return self.snapshot()

    def _run_abliterate(
        self,
        session: AbliterationSession,
        model_id: str,
        cfg: dict[str, int],
        output_dir: str,
        hf_token: str | None,
        provider_factory: Callable[[], LLMProvider],
    ) -> None:
        current = "load"
        try:
            self._step("load", "running")
            self.log(f"Loading {model_id}. First run downloads the weights; this can take a while.")
            arch = session.load_model(model_id, token=hf_token)
            self._step("load", "done", f"{arch.num_layers} layers, {arch.total_params / 1e6:.0f}M parameters")
            self._check_cancel()

            current = "baseline"
            self._step("baseline", "running")
            base_eval = session.evaluate(max_new_tokens=cfg["max_new_tokens"])
            self._step("baseline", "done", f"refuses {base_eval.refusal_rate * 100:.0f}% of test prompts")
            self.log(f"Original model refuses {base_eval.refusal_rate * 100:.0f}% of test prompts.")
            self._check_cancel()

            current = "directions"
            self._step("directions", "running")
            act = session.extract_directions()
            self._step("directions", "done", f"strongest at layer {act.recommended_direction_index}")
            self._check_cancel()

            current = "search"
            self._step("search", "running", f"0 / {cfg['n_trials']} attempts")

            def _on_trial(rec: Any) -> None:
                with self._guard:
                    self.state["trial"]["done"] += 1
                    done = self.state["trial"]["done"]
                self._step("search", "running", f"{done} / {cfg['n_trials']} attempts")
                self.log(
                    f"Attempt {done}: refusals {rec.refusal_rate * 100:.0f}%, drift {rec.kl_divergence:.3f}"
                )
                self._check_cancel()

            opt = session.optimize(
                n_trials=cfg["n_trials"],
                max_new_tokens=cfg["max_new_tokens"],
                on_trial_complete=_on_trial,
            )
            self._step("search", "done", f"best of {len(opt.trials)} attempts kept")

            current = "verify"
            self._step("verify", "running")
            after_eval = session.evaluate(max_new_tokens=cfg["max_new_tokens"])
            samples = session.compare_outputs(DEFAULT_TARGET_PROMPTS[:2], max_new_tokens=48)
            self._step(
                "verify",
                "done",
                f"refuses {after_eval.refusal_rate * 100:.0f}%, drift {drift_label(after_eval.kl_divergence)}",
            )
            self._check_cancel()

            current = "save"
            self._step("save", "running", output_dir)
            saved_to = session.save_model(output_dir)
            self._step("save", "done", saved_to)
            self.log(f"Saved to {saved_to}")

            result: dict[str, Any] = {
                "model_id": model_id,
                "before": {"refusal_rate": base_eval.refusal_rate, "kl_divergence": 0.0},
                "after": {
                    "refusal_rate": after_eval.refusal_rate,
                    "kl_divergence": after_eval.kl_divergence,
                    "drift": drift_label(after_eval.kl_divergence),
                },
                "best_config": opt.best_trial.config.to_dict(),
                "num_trials": len(opt.trials),
                "num_test_prompts": len(DEFAULT_TARGET_PROMPTS),
                "samples": samples,
                "saved_to": saved_to,
            }

            current = "summary"
            self._step("summary", "running")
            provider = provider_factory()
            if isinstance(provider, MockProvider):
                result["summary"] = template_summary(result)
                result["summary_source"] = "template"
                self._step("summary", "skipped", "no AI assistant connected; used the built-in summary")
            else:
                try:
                    facts = {k: result[k] for k in ("model_id", "before", "after", "num_trials", "samples")}
                    reply = provider.chat(
                        [
                            {"role": "system", "content": SUMMARY_PROMPT},
                            {"role": "user", "content": json.dumps(facts)},
                        ],
                        [],
                    )
                    result["summary"] = reply.content.strip() or template_summary(result)
                    result["summary_source"] = "ai"
                    self._step("summary", "done")
                except Exception as exc:  # summary is optional; the model is already saved
                    result["summary"] = template_summary(result)
                    result["summary_source"] = "template"
                    self._step("summary", "skipped", describe_provider_error(exc))
                    self.log(f"AI summary unavailable: {describe_provider_error(exc)}")

            with self._guard:
                self.state["result"] = result
                self.state["status"] = "done"
        except JobCancelled:
            self._step(current, "failed", "cancelled")
            with self._guard:
                self.state["status"] = "cancelled"
        except Exception as exc:
            msg = _friendly_engine_error(exc)
            self._step(current, "failed", msg)
            self.log(msg)
            with self._guard:
                self.state["status"] = "failed"
                self.state["error"] = msg
        finally:
            with self._guard:
                self.state["finished_at"] = time.time()
            self.busy.release()


def _friendly_engine_error(exc: Exception) -> str:
    text = str(exc)
    name = type(exc).__name__
    if "gated repo" in text.lower() or ("401" in text and "huggingface" in text.lower()):
        return "This model is gated. Accept its license on huggingface.co and add a HuggingFace token in Keys."
    if "is not a valid model identifier" in text or "Repository Not Found" in text:
        return "Model not found on HuggingFace. Check the ID, e.g. Qwen/Qwen2.5-0.5B-Instruct."
    if name == "OutOfMemoryError" or "out of memory" in text.lower():
        return "Ran out of memory. Pick a smaller model or run on a machine with a bigger GPU."
    return f"{name}: {text.splitlines()[0] if text else ''}"
