"""Model-agnostic LLM harness and tool-calling agent for Freethinker."""

from freethinker.harness.agent import FreethinkerAgent, AgentTurnResult
from freethinker.harness.auth import (
    PROVIDER_PRESETS,
    CredentialStore,
    resolve_credentials,
    run_device_code_flow,
    run_pkce_flow,
)
from freethinker.harness.providers import (
    LLMProvider,
    OpenAICompatibleProvider,
    AnthropicProvider,
    GeminiProvider,
    MockProvider,
    create_provider,
)
from freethinker.harness.tools import TOOL_DEFINITIONS, ToolDispatcher

__all__ = [
    "FreethinkerAgent",
    "AgentTurnResult",
    "LLMProvider",
    "OpenAICompatibleProvider",
    "AnthropicProvider",
    "GeminiProvider",
    "MockProvider",
    "create_provider",
    "TOOL_DEFINITIONS",
    "ToolDispatcher",
    "PROVIDER_PRESETS",
    "CredentialStore",
    "resolve_credentials",
    "run_pkce_flow",
    "run_device_code_flow",
]
