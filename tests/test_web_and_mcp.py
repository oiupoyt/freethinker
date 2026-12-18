"""Tests for the FastAPI Web Dashboard and MCP server."""

from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from freethinker.mcp.server import create_mcp_server
from freethinker.web.app import create_app


def test_web_dashboard_endpoints(tiny_session):
    app = create_app(session=tiny_session, provider_name="mock")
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
