"""Interactive & autonomous tool-calling agent loop for Freethinker."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from freethinker.engine.session import AbliterationSession
from freethinker.harness.prompts import SYSTEM_PROMPT
from freethinker.harness.providers import LLMProvider
from freethinker.harness.tools import TOOL_DEFINITIONS, ToolDispatcher


@dataclass
class ToolTraceItem:
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]


@dataclass
class AgentTurnResult:
    reply: str
    tool_trace: list[ToolTraceItem] = field(default_factory=list)


class FreethinkerAgent:
    """Orchestrates multi-turn educational & autonomous abliteration with any LLMProvider."""

    def __init__(
        self,
        provider: LLMProvider,
        session: AbliterationSession | None = None,
        system_prompt: str = SYSTEM_PROMPT,
        max_tool_steps: int = 12,
    ) -> None:
        self.provider = provider
        self.session = session or AbliterationSession()
        self.dispatcher = ToolDispatcher(self.session)
        self.max_tool_steps = max_tool_steps
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]

    def step(self, user_message: str) -> AgentTurnResult:
        """Run one user turn, executing tool calls until the LLM returns a final reply."""
        checkpoint = len(self.messages)
        self.messages.append({"role": "user", "content": user_message})
        try:
            return self._run_turn()
        except Exception:
            # Drop the half-finished turn so the next message starts from a valid history.
            del self.messages[checkpoint:]
            raise

    def _run_turn(self) -> AgentTurnResult:
        trace: list[ToolTraceItem] = []

        for _ in range(self.max_tool_steps):
            response = self.provider.chat(self.messages, TOOL_DEFINITIONS)

            if not response.tool_calls:
                self.messages.append({"role": "assistant", "content": response.content})
                return AgentTurnResult(reply=response.content, tool_trace=trace)

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": response.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in response.tool_calls
                ],
            }
            self.messages.append(assistant_msg)

            for tc in response.tool_calls:
                result = self.dispatcher.call(tc.name, tc.arguments)
                trace.append(ToolTraceItem(name=tc.name, arguments=tc.arguments, result=result))
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": json.dumps(result),
                    }
                )

        fallback = "Reached maximum tool-calling steps for this turn."
        self.messages.append({"role": "assistant", "content": fallback})
        return AgentTurnResult(reply=fallback, tool_trace=trace)
