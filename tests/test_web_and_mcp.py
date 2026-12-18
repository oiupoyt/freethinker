"""Tests for the FastAPI Web Dashboard and MCP server."""

from __future__ import annotations

import asyncio
import time

import httpx
from fastapi.testclient import TestClient

from freethinker.harness.auth import CredentialStore
from freethinker.mcp.server import create_mcp_server
from freethinker.web.app import create_app


def _store(tmp_path):
    return CredentialStore(path=tmp_path / "credentials.json")


def test_web_dashboard_endpoints(tiny_session, tmp_path):
    app = create_app(session=tiny_session, provider_name="mock", store=_store(tmp_path))
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "Freethinker" in home.text

    st = client.get("/api/status").json()
    assert st["session"]["model_loaded"] is True

    ext = client.post("/api/tools/extract_directions", json={}).json()
    assert ext["result"]["num_layers"] == 4

    dirs = client.get("/api/directions").json()
    assert dirs["extracted"] is True
    assert len(dirs["layer_stats"]) == 4

    opt = client.post("/api/tools/optimize_ablation", json={"n_trials": 2, "max_new_tokens": 4}).json()
    assert opt["result"]["num_trials"] == 2

    trials = client.get("/api/trials").json()
    assert trials["num_trials"] == 2

    chat = client.post("/api/chat", json={"message": "Explain KL divergence"}).json()
    assert "reply" in chat


def test_tool_errors_are_http_errors(tmp_path):
    client = TestClient(create_app(provider_name="mock", store=_store(tmp_path)))
    res = client.post("/api/tools/extract_directions", json={})
    assert res.status_code == 400
    assert "No model is loaded" in res.json()["detail"]
    assert client.post("/api/tools/nope", json={}).status_code == 404


def test_chat_provider_failure_returns_readable_error(tiny_session, tmp_path):
    app = create_app(session=tiny_session, provider_name="mock", store=_store(tmp_path))

    class Boom:
        def chat(self, messages, tools):
            req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
            resp = httpx.Response(401, json={"error": {"message": "bad key"}}, request=req)
            raise httpx.HTTPStatusError("401", request=req, response=resp)

    client = TestClient(app)
    state = app.state.lab
    state["agent"].provider = Boom()
    before = len(state["agent"].messages)
    res = client.post("/api/chat", json={"message": "hi"})
    assert res.status_code == 502
    assert "rejected" in res.json()["detail"]
    assert len(state["agent"].messages) == before


def test_one_click_abliterate_job(tiny_session, tmp_path, monkeypatch):
    arch = tiny_session.arch_report
    monkeypatch.setattr(tiny_session, "load_model", lambda model_id, token=None: arch)
    monkeypatch.setitem(__import__("freethinker.web.jobs", fromlist=["PRESETS"]).PRESETS, "quick",
                        {"n_trials": 2, "max_new_tokens": 4})
    client = TestClient(create_app(session=tiny_session, provider_name="mock", store=_store(tmp_path)))

    out = tmp_path / "out"
    res = client.post("/api/abliterate", json={"model_id": "tiny", "preset": "quick", "output_dir": str(out)})
    assert res.status_code == 202
    assert client.post("/api/abliterate", json={"model_id": "tiny"}).status_code == 409

    deadline = time.time() + 120
    job = None
    while time.time() < deadline:
        job = client.get("/api/job").json()["job"]
        if job["status"] != "running":
            break
        time.sleep(0.2)
    assert job["status"] == "done", job
    result = job["result"]
    assert result["num_trials"] == 2
    assert result["summary_source"] == "template"
    assert (out / "config.json").exists()
    assert client.get("/api/status").json()["busy"] is False


def test_config_reports_providers_without_secrets(tmp_path):
    store = _store(tmp_path)
    store.set_api_key("openai", "sk-secret")
    client = TestClient(create_app(provider_name="mock", store=store))
    cfg = client.get("/api/config").json()
    assert "sk-secret" not in str(cfg)
    assert next(p for p in cfg["providers"] if p["id"] == "openai")["configured"] is True
    assert client.post("/api/config/llm", json={"provider": "bogus"}).status_code == 400


def test_mcp_server_registers_tools(tiny_session):
    server = create_mcp_server(session=tiny_session)
    assert server.name == "freethinker"

    async def _check():
        tools = await server.list_tools()
        status_res = await server.call_tool("get_session_status", {})
        return [t.name for t in tools], status_res

    tool_names, status_res = asyncio.run(_check())
    assert "load_model" in tool_names
    assert "extract_directions" in tool_names
    assert "optimize_ablation" in tool_names
    assert len(tool_names) == 10
    assert status_res is not None


def test_model_picker_endpoints(tiny_session, tmp_path, monkeypatch):
    import freethinker.web.app as web_app

    seen = {}

    def fake_list(provider, key, url=None):
        seen["key"] = key
        return ["gpt-4o-mini", "gpt-4.1", "o4-mini"]

    monkeypatch.setattr(web_app, "list_provider_models", fake_list)
    app = create_app(session=tiny_session, provider_name="mock", store=_store(tmp_path))
    client = TestClient(app)

    assert client.get("/api/config/llm/models").status_code == 400
    res = client.post("/api/config/llm", json={"provider": "openai", "api_key": "sk-test"}).json()
    assert res["models"] == ["gpt-4o-mini", "gpt-4.1", "o4-mini"]

    app.state.lab["agent"].messages.append({"role": "user", "content": "keep me"})
    listed = client.get("/api/config/llm/models").json()
    assert listed["current"] == "gpt-4o-mini" and seen["key"] == "sk-test"
    assert "sk-test" not in str(listed)

    assert client.put("/api/config/llm/model", json={"model": " "}).status_code == 400
    put = client.put("/api/config/llm/model", json={"model": "gpt-4.1"}).json()
    assert put["provider"]["model"] == "gpt-4.1"
    assert app.state.lab["agent"].messages[-1]["content"] == "keep me"
    assert _store(tmp_path).get_settings()["model"] == "gpt-4.1"


def test_list_provider_models_parses_and_strips_prefix(monkeypatch):
    from freethinker.harness import providers

    def handler(request):
        assert request.headers["authorization"] == "Bearer k"
        return httpx.Response(200, json={"data": [{"id": "models/gemini-2.5-flash"}, {"id": "b"}, {"id": "b"}]})

    real_client = httpx.Client
    monkeypatch.setattr(providers.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler)))
    assert providers.list_provider_models("gemini", "k") == ["b", "gemini-2.5-flash"]
