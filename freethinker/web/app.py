"""FastAPI backend for the Freethinker educational abliteration dashboard."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from freethinker.engine.session import AbliterationSession
from freethinker.harness.agent import FreethinkerAgent
from freethinker.harness.auth import HF_PROVIDER_KEY, PROVIDER_PRESETS, CredentialStore
from freethinker.harness.providers import create_provider, describe_provider_error, list_provider_models
from freethinker.harness.tools import ToolDispatcher
from freethinker.web.catalog import inspect_folder, memory_budget, scan_local, search_hub
from freethinker.web.jobs import PRESETS, JobRunner, default_output_dir

STATIC_DIR = Path(__file__).parent / "static"

# Providers offered in the dashboard. OAuth-only presets stay CLI-only (they need a client id).
DASHBOARD_PROVIDERS: list[tuple[str, str, bool, str]] = [
    # (id, label, needs_key, where to get a key)
    ("openai", "OpenAI", True, "https://platform.openai.com/api-keys"),
    ("anthropic", "Anthropic (Claude)", True, "https://console.anthropic.com/settings/keys"),
    ("gemini", "Google Gemini", True, "https://aistudio.google.com/apikey"),
    ("openrouter", "OpenRouter", True, "https://openrouter.ai/keys"),
    ("groq", "Groq", True, "https://console.groq.com/keys"),
    ("deepseek", "DeepSeek", True, "https://platform.deepseek.com/api_keys"),
    ("mistral", "Mistral", True, "https://console.mistral.ai/api-keys"),
    ("together", "Together", True, "https://api.together.ai/settings/api-keys"),
    ("xai", "xAI (Grok)", True, "https://console.x.ai"),
    ("ollama", "Ollama (local, no key)", False, "https://ollama.com"),
]

# Offline fallback when the Hub search can't be reached.
SUGGESTED_MODELS: list[dict[str, Any]] = [
    {"id": "Qwen/Qwen2.5-0.5B-Instruct", "note": "0.5B, runs on CPU in a few minutes", "gated": False},
    {"id": "HuggingFaceTB/SmolLM2-360M-Instruct", "note": "360M, fastest", "gated": False},
    {"id": "Qwen/Qwen2.5-1.5B-Instruct", "note": "1.5B, better quality, GPU recommended", "gated": False},
    {"id": "meta-llama/Llama-3.2-1B-Instruct", "note": "1B, needs a HuggingFace token", "gated": True},
    {"id": "google/gemma-2-2b-it", "note": "2B, needs a HuggingFace token", "gated": True},
]


class ChatRequest(BaseModel):
    message: str


class LLMConfigRequest(BaseModel):
    provider: str
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None


class ModelChoiceRequest(BaseModel):
    model: str


class FolderRequest(BaseModel):
    path: str


class HFTokenRequest(BaseModel):
    token: str


class AbliterateRequest(BaseModel):
    model_id: str
    preset: Literal["quick", "thorough"] = "quick"
    output_dir: str | None = None


def create_app(
    session: AbliterationSession | None = None,
    provider_name: str | None = None,
    model_name: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    store: CredentialStore | None = None,
) -> FastAPI:
    """Create and configure the Freethinker FastAPI application."""
    app = FastAPI(title="Freethinker", version="0.1.0")

    lab_session = session or AbliterationSession()
    creds = store or CredentialStore()
    lab_session.hf_token = creds.hf_token()
    saved = creds.get_settings()
    p_name = provider_name or os.environ.get("FREETHINKER_PROVIDER") or saved.get("provider") or "mock"
    m_name = model_name or os.environ.get("FREETHINKER_MODEL") or (
        saved.get("model") if saved.get("provider") == p_name else None
    )
    p_url = base_url or os.environ.get("FREETHINKER_BASE_URL") or (
        saved.get("base_url") if saved.get("provider") == p_name else None
    )
    p_key = api_key or os.environ.get("FREETHINKER_API_KEY")

    busy = threading.Lock()
    state: dict[str, Any] = {"session": lab_session, "dispatcher": ToolDispatcher(lab_session)}

    def _set_driver(provider: str, model: str | None, key: str | None, url: str | None) -> None:
        preset = PROVIDER_PRESETS.get(provider)
        chosen = model or (preset.default_model if preset else None)
        state["provider_info"] = {"provider": provider, "model": chosen, "base_url": url}
        state["driver_key"] = key  # never returned by any endpoint
        state["agent"] = FreethinkerAgent(
            provider=create_provider(provider, chosen, api_key=key, base_url=url),
            session=lab_session,
        )

    _set_driver(p_name, m_name, p_key, p_url)
    jobs = JobRunner(busy)
    app.state.lab = state

    def _busy_error() -> HTTPException:
        snap = jobs.snapshot()
        if snap and snap["status"] == "running":
            return HTTPException(409, "Abliteration is running. Wait for it to finish or cancel it.")
        return HTTPException(409, "Another action is still running. Wait for it to finish.")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        return {
            "session": state["session"].status(),
            "provider": state["provider_info"],
            "busy": busy.locked(),
        }

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        info = state["provider_info"]
        summary = creds.status_summary()
        hf_stored = creds.get(HF_PROVIDER_KEY) is not None
        return {
            "llm": {
                **info,
                "connected": info["provider"] != "mock",
                "key_source": summary.get(info["provider"], {}).get("source"),
            },
            "hf": {"configured": creds.hf_token() is not None, "stored": hf_stored},
            "providers": [
                {
                    "id": pid,
                    "label": label,
                    "needs_key": needs_key,
                    "key_url": key_url,
                    "default_model": PROVIDER_PRESETS[pid].default_model,
                    "configured": summary.get(pid, {}).get("configured", False),
                }
                for pid, label, needs_key, key_url in DASHBOARD_PROVIDERS
            ],
            "presets": PRESETS,
        }

    @app.post("/api/config/llm")
    def set_llm(req: LLMConfigRequest) -> dict[str, Any]:
        provider = req.provider.lower().strip()
        if provider not in PROVIDER_PRESETS or provider == "mock":
            raise HTTPException(400, f"Unknown provider: {req.provider}")
        key = (req.api_key or "").strip() or None
        url = (req.base_url or "").strip() or None
        if key is None:
            stored = creds.get(provider)
            key = stored.get("access_token") if stored else None
            if key is None:
                key = next((os.environ[v] for v in PROVIDER_PRESETS[provider].env_vars if os.environ.get(v)), None)
        if key is None and dict((p[0], p[2]) for p in DASHBOARD_PROVIDERS).get(provider, True):
            raise HTTPException(400, "Paste an API key first.")
        try:
            models = list_provider_models(provider, key, url)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if req.api_key:
            creds.set_api_key(provider, key, base_url=url)
        model = (req.model or "").strip() or None
        _set_driver(provider, model, key, url)
        creds.update_settings(provider=provider, model=state["provider_info"]["model"], base_url=url)
        return {"ok": True, "provider": state["provider_info"], "models": models}

    @app.get("/api/config/llm/models")
    def get_llm_models() -> dict[str, Any]:
        info = state["provider_info"]
        if info["provider"] == "mock":
            raise HTTPException(400, "Connect an AI provider first.")
        try:
            models = list_provider_models(info["provider"], state["driver_key"], info["base_url"])
        except ValueError as exc:
            raise HTTPException(502, str(exc)) from exc
        return {"models": models, "current": info["model"]}

    @app.put("/api/config/llm/model")
    def set_llm_model(req: ModelChoiceRequest) -> dict[str, Any]:
        info = state["provider_info"]
        model = req.model.strip()
        if info["provider"] == "mock":
            raise HTTPException(400, "Connect an AI provider first.")
        if not model:
            raise HTTPException(400, "Choose a model.")
        if busy.locked():
            raise _busy_error()
        history = state["agent"].messages
        _set_driver(info["provider"], model, state["driver_key"], info["base_url"])
        state["agent"].messages = history
        creds.update_settings(model=model)
        return {"ok": True, "provider": state["provider_info"]}

    @app.delete("/api/config/llm")
    def clear_llm() -> dict[str, Any]:
        info = state["provider_info"]
        if info["provider"] != "mock":
            creds.delete(info["provider"])
        _set_driver("mock", None, None, None)
        creds.update_settings(provider="mock", model=None, base_url=None)
        return {"ok": True}

    @app.post("/api/config/hf")
    def set_hf(req: HFTokenRequest) -> dict[str, Any]:
        token = req.token.strip()
        if not token:
            raise HTTPException(400, "Paste a HuggingFace token first.")
        try:
            with httpx.Client(timeout=15.0) as client:
                r = client.get("https://huggingface.co/api/whoami-v2", headers={"Authorization": f"Bearer {token}"})
        except httpx.HTTPError as exc:
            raise HTTPException(400, f"Could not reach huggingface.co: {exc}") from exc
        if r.status_code != 200:
            raise HTTPException(400, "HuggingFace rejected this token. Create a read token at huggingface.co/settings/tokens.")
        creds.set_api_key(HF_PROVIDER_KEY, token)
        lab_session.hf_token = token
        return {"ok": True, "user": r.json().get("name")}

    @app.delete("/api/config/hf")
    def clear_hf() -> dict[str, Any]:
        creds.delete(HF_PROVIDER_KEY)
        lab_session.hf_token = creds.hf_token()
        return {"ok": True}

    @app.get("/api/models/local")
    def get_local_models() -> dict[str, Any]:
        return {"models": scan_local(), "budget": memory_budget()}

    @app.post("/api/models/folder")
    def check_folder(req: FolderRequest) -> dict[str, Any]:
        try:
            return {"model": inspect_folder(req.path.strip())}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/models/hub")
    def get_hub_models(q: str = "", sort: Literal["downloads", "likes", "trendingScore"] = "downloads") -> dict[str, Any]:
        try:
            models = search_hub(q, sort=sort, token=lab_session.hf_token)
        except httpx.HTTPError as exc:
            raise HTTPException(
                502, f"Couldn't search HuggingFace ({type(exc).__name__}). Check your internet connection."
            ) from exc
        return {"models": models, "budget": memory_budget()}

    @app.get("/api/models/fallback")
    def get_fallback_models() -> dict[str, Any]:
        return {"models": SUGGESTED_MODELS}

    @app.post("/api/abliterate", status_code=202)
    def abliterate(req: AbliterateRequest) -> dict[str, Any]:
        model_id = req.model_id.strip()
        if not model_id:
            raise HTTPException(400, "Enter a model ID, e.g. Qwen/Qwen2.5-0.5B-Instruct.")
        try:
            return jobs.start_abliterate(
                session=state["session"],
                model_id=model_id,
                preset=req.preset,
                output_dir=(req.output_dir or "").strip() or None,
                hf_token=lab_session.hf_token,
                provider_factory=lambda: state["agent"].provider,
            )
        except RuntimeError:
            raise _busy_error()

    @app.get("/api/job")
    def get_job() -> dict[str, Any]:
        return {"job": jobs.snapshot()}

    @app.post("/api/job/cancel")
    def cancel_job() -> dict[str, Any]:
        return {"cancelled": jobs.cancel()}

    @app.get("/api/default-output-dir")
    def get_default_output_dir(model_id: str) -> dict[str, str]:
        return {"output_dir": default_output_dir(model_id)}

    @app.get("/api/auth/status")
    def get_auth_status() -> dict[str, Any]:
        return {"providers": creds.status_summary()}

    @app.get("/api/directions")
    def get_directions() -> dict[str, Any]:
        act = state["session"].activation_report
        if act is None:
            return {"extracted": False, "layer_stats": [], "recommended_direction_index": None}
        data = act.to_dict()
        data["extracted"] = True
        if state["session"].active_handle is not None:
            data["active_alphas"] = [round(a, 4) for a in state["session"].active_handle.layer_alphas]
        return data

    @app.get("/api/trials")
    def get_trials() -> dict[str, Any]:
        opt = state["session"].optimization_result
        if opt is None:
            return {"num_trials": 0, "trials": [], "pareto_frontier": [], "best_trial": None}
        return opt.to_dict()

    @app.post("/api/tools/{tool_name}")
    def run_tool(tool_name: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        if not busy.acquire(blocking=False):
            raise _busy_error()
        try:
            res = state["dispatcher"].call(tool_name, payload or {})
        finally:
            busy.release()
        if "error" in res:
            code = 404 if res["error"].startswith("Unknown tool:") else 400
            raise HTTPException(code, res["error"])
        return {"result": res, "status": state["session"].status()}

    @app.post("/api/chat")
    def chat(req: ChatRequest) -> dict[str, Any]:
        if not req.message.strip():
            raise HTTPException(400, "Type a message first.")
        if not busy.acquire(blocking=False):
            raise _busy_error()
        try:
            turn = state["agent"].step(req.message)
        except Exception as exc:
            raise HTTPException(502, describe_provider_error(exc)) from exc
        finally:
            busy.release()
        return {
            "reply": turn.reply,
            "tool_trace": [
                {"name": t.name, "arguments": t.arguments, "result": t.result} for t in turn.tool_trace
            ],
            "status": state["session"].status(),
        }

    return app
