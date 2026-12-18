"""FastAPI backend for the Freethinker educational abliteration dashboard."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from freethinker.engine.session import AbliterationSession
from freethinker.harness.agent import FreethinkerAgent
from freethinker.harness.providers import create_provider
from freethinker.harness.tools import ToolDispatcher

STATIC_DIR = Path(__file__).parent / "static"


class ChatRequest(BaseModel):
    message: str


class ProviderRequest(BaseModel):
    provider: str = "mock"
    model: str = "gpt-4o-mini"
    api_key: str | None = None
    base_url: str | None = None


def create_app(
    session: AbliterationSession | None = None,
    provider_name: str | None = None,
    model_name: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> FastAPI:
    """Create and configure the Freethinker FastAPI application."""
    app = FastAPI(title="Freethinker — Educational Abliteration Lab", version="0.1.0")

    lab_session = session or AbliterationSession()
    p_name = provider_name or os.environ.get("FREETHINKER_PROVIDER", "mock")
    m_name = model_name or os.environ.get("FREETHINKER_MODEL", "gpt-4o-mini")
    p_key = api_key or os.environ.get("FREETHINKER_API_KEY")
    p_url = base_url or os.environ.get("FREETHINKER_BASE_URL")

    state: dict[str, Any] = {
        "session": lab_session,
        "dispatcher": ToolDispatcher(lab_session),
        "provider_info": {"provider": p_name, "model": m_name, "base_url": p_url},
        "agent": FreethinkerAgent(
            provider=create_provider(p_name, m_name, api_key=p_key, base_url=p_url),
            session=lab_session,
        ),
    }

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        return {
            "session": state["session"].status(),
            "provider": state["provider_info"],
        }

    @app.get("/api/auth/status")
    def get_auth_status() -> dict[str, Any]:
        from freethinker.harness.auth import CredentialStore

        return {"providers": CredentialStore().status_summary()}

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
        res = state["dispatcher"].call(tool_name, payload or {})
        if "error" in res and res["error"].startswith("Unknown tool:"):
            raise HTTPException(status_code=404, detail=res["error"])
        return {"result": res, "status": state["session"].status()}

    @app.post("/api/provider")
    def set_provider(req: ProviderRequest) -> dict[str, Any]:
        provider = create_provider(
            provider=req.provider,
            model=req.model,
            api_key=req.api_key,
            base_url=req.base_url,
        )
        state["provider_info"] = {
            "provider": req.provider,
            "model": req.model,
            "base_url": req.base_url,
        }
        state["agent"] = FreethinkerAgent(provider=provider, session=state["session"])
        return {"ok": True, "provider": state["provider_info"]}

    @app.post("/api/chat")
    def chat(req: ChatRequest) -> dict[str, Any]:
        turn = state["agent"].step(req.message)
        return {
            "reply": turn.reply,
            "tool_trace": [
                {"name": t.name, "arguments": t.arguments, "result": t.result}
                for t in turn.tool_trace
            ],
            "status": state["session"].status(),
        }

    return app
