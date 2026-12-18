"""Model-agnostic LLM driver providers (OpenAI-compatible, Ollama, Anthropic, Gemini, Mock)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ProviderResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMProvider(Protocol):
    """Protocol for any LLM backend that supports tool-calling."""

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ProviderResponse:
        ...


class OpenAICompatibleProvider:
    """Works with OpenAI, Ollama (/v1), vLLM, LM Studio, OpenRouter, Groq, Together, etc."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "ollama")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ProviderResponse:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        msg = data["choices"][0]["message"]
        content = msg.get("content") or ""
        calls: list[ToolCall] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            raw_args = fn.get("arguments", "{}")
            args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            calls.append(ToolCall(id=tc.get("id", "call_0"), name=fn["name"], arguments=args))
        return ProviderResponse(content=content, tool_calls=calls)


class AnthropicProvider:
    """Anthropic Messages API driver with native tool_use support."""

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com",
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ProviderResponse:
        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        anth_msgs: list[dict[str, Any]] = []
        for m in messages:
            role = m["role"]
            if role == "system":
                continue
            if role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": m.get("tool_call_id", "call_0"),
                    "content": m["content"],
                }
                # All results for one assistant turn belong in a single user message.
                prev = anth_msgs[-1] if anth_msgs else None
                if prev and prev["role"] == "user" and isinstance(prev["content"], list):
                    prev["content"].append(block)
                else:
                    anth_msgs.append({"role": "user", "content": [block]})
            elif role == "assistant" and m.get("tool_calls"):
                blocks: list[dict[str, Any]] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for tc in m["tool_calls"]:
                    fn = tc["function"]
                    args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
                    blocks.append({"type": "tool_use", "id": tc["id"], "name": fn["name"], "input": args})
                anth_msgs.append({"role": "assistant", "content": blocks})
            else:
                anth_msgs.append({"role": role, "content": m.get("content", "")})

        anth_tools = [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "input_schema": t["function"]["parameters"],
            }
            for t in tools
        ]
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 16000,
            "messages": anth_msgs,
        }
        if anth_tools:
            payload["tools"] = anth_tools
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/v1/messages", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        texts: list[str] = []
        calls: list[ToolCall] = []
        for block in data.get("content", []):
            if block["type"] == "text":
                texts.append(block["text"])
            elif block["type"] == "tool_use":
                calls.append(ToolCall(id=block["id"], name=block["name"], arguments=block.get("input", {})))
        return ProviderResponse(content="\n".join(texts), tool_calls=calls)


class GeminiProvider:
    """Google Gemini API driver (via OpenAI-compatible endpoint)."""

    def __init__(self, model: str = "gemini-2.5-flash", api_key: str | None = None) -> None:
        key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self._inner = OpenAICompatibleProvider(
            model=model,
            api_key=key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        )

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ProviderResponse:
        return self._inner.chat(messages, tools)


class MockProvider:
    """Deterministic scripted/heuristic provider for offline testing and demos without API keys."""

    def __init__(self, scripted_responses: list[ProviderResponse] | None = None) -> None:
        self._script = list(scripted_responses or [])
        self._idx = 0

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ProviderResponse:
        if self._idx < len(self._script):
            resp = self._script[self._idx]
            self._idx += 1
            return resp
        last_msg = messages[-1]
        if last_msg["role"] == "tool":
            return ProviderResponse(
                content=f"Completed tool execution. Result summary: {last_msg['content'][:300]}"
            )
        return ProviderResponse(
            content=(
                "Freethinker Mock Driver active. Connect an OpenAI/Ollama/Anthropic/Gemini key to use a live LLM, "
                "or use the direct CLI/Dashboard controls."
            )
        )


def create_provider(
    provider: str = "openai",
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> LLMProvider:
    """Factory for creating any supported LLM provider (API key or OAuth subscription)."""
    from freethinker.harness.auth import PROVIDER_PRESETS, resolve_credentials

    p = provider.lower().strip()
    if p == "mock":
        return MockProvider()

    preset = PROVIDER_PRESETS.get(p)
    resolved_key, resolved_url = resolve_credentials(p, explicit_api_key=api_key, explicit_base_url=base_url)
    chosen_model = model or (preset.default_model if preset else "gpt-4o-mini")

    if preset and preset.kind == "anthropic":
        return AnthropicProvider(model=chosen_model, api_key=resolved_key, base_url=resolved_url)

    return OpenAICompatibleProvider(
        model=chosen_model,
        api_key=resolved_key or ("ollama" if p in ("ollama", "vllm") else ""),
        base_url=resolved_url,
    )


def describe_provider_error(exc: Exception) -> str:
    """Turn an HTTP/network failure from a driver LLM into a sentence a non-expert can act on."""
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        try:
            body = exc.response.json()
            detail = body.get("error", body)
            if isinstance(detail, dict):
                detail = detail.get("message") or json.dumps(detail)
        except ValueError:
            detail = exc.response.text
        detail = str(detail)[:300]
        if code in (401, 403):
            return f"The API key was rejected ({code}). Check that it is correct and has access. {detail}"
        if code == 404:
            return f"Model or endpoint not found ({code}). Check the model name. {detail}"
        if code == 429:
            return f"Rate limited or out of credit ({code}). {detail}"
        return f"The AI provider returned an error ({code}). {detail}"
    if isinstance(exc, httpx.ConnectError):
        return f"Could not reach the AI provider: {exc}. Is the URL right, and is the server running?"
    if isinstance(exc, httpx.TimeoutException):
        return "The AI provider took too long to answer. Try again."
    return f"{type(exc).__name__}: {exc}"


def list_provider_models(provider: str, api_key: str | None, base_url: str | None = None) -> list[str]:
    """List model IDs the key can use. Doubles as the key check. Raises ValueError with a readable message."""
    from freethinker.harness.auth import PROVIDER_PRESETS

    preset = PROVIDER_PRESETS.get(provider)
    if preset is None or preset.kind == "mock":
        raise ValueError(f"Unknown provider: {provider}")
    url = (base_url or preset.base_url).rstrip("/")
    if preset.kind == "anthropic":
        headers = {"x-api-key": api_key or "", "anthropic-version": "2023-06-01"}
        target = f"{url}/v1/models?limit=1000"
    else:
        headers = {"Authorization": f"Bearer {api_key or 'none'}"}
        target = f"{url}/models"
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(target, headers=headers)
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError as exc:
        raise ValueError(describe_provider_error(exc)) from exc
    except ValueError as exc:
        raise ValueError(f"The provider returned an unreadable model list: {exc}") from exc

    items = data.get("data") if isinstance(data, dict) else data
    if not isinstance(items, list):
        items = data.get("models", []) if isinstance(data, dict) else []
    ids: list[str] = []
    for item in items:
        mid = item.get("id") or item.get("name") if isinstance(item, dict) else item
        if isinstance(mid, str) and mid:
            # Gemini's OpenAI-compatible list prefixes ids with "models/".
            ids.append(mid.removeprefix("models/"))
    return sorted(set(ids))


def verify_provider_key(provider: str, api_key: str | None, base_url: str | None = None) -> None:
    """Make one cheap authenticated request (list models). Raises with a readable message on failure."""
    list_provider_models(provider, api_key, base_url)
