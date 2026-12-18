"""Tests for the model-agnostic LLM harness and tool dispatcher."""

from __future__ import annotations

from freethinker.harness.agent import FreethinkerAgent
from freethinker.harness.providers import MockProvider, ProviderResponse, ToolCall
from freethinker.harness.tools import ToolDispatcher


def test_tool_dispatcher_workflow(tiny_session):
    dispatcher = ToolDispatcher(tiny_session)

    status = dispatcher.call("get_session_status")
    assert status["model_loaded"] is True
    assert status["architecture"]["num_layers"] == 4

    ext = dispatcher.call("extract_directions")
    assert ext["num_layers"] == 4
    assert "recommended_direction_index" in ext

    ab = dispatcher.call("apply_ablation", {"direction_index": "per_layer", "max_weight": 0.9})
    assert ab["applied"] is True

    ev = dispatcher.call("evaluate_model", {"max_new_tokens": 6})
    assert "refusal_rate" in ev and "kl_divergence" in ev

    rest = dispatcher.call("restore_base_weights")
    assert rest["restored"] is True


def test_agent_executes_scripted_tool_calls(tiny_session):
    provider = MockProvider(
        scripted_responses=[
            ProviderResponse(
                content="Let me inspect the model and extract refusal directions.",
                tool_calls=[
                    ToolCall(id="tc_1", name="inspect_architecture", arguments={}),
                    ToolCall(id="tc_2", name="extract_directions", arguments={}),
                ],
            ),
            ProviderResponse(
                content="Extracted 4 layer directions successfully.",
                tool_calls=[],
            ),
        ]
    )
    agent = FreethinkerAgent(provider=provider, session=tiny_session)
    turn = agent.step("Inspect the model and extract directions.")

    assert turn.reply == "Extracted 4 layer directions successfully."
    assert len(turn.tool_trace) == 2
    assert turn.tool_trace[0].name == "inspect_architecture"
    assert turn.tool_trace[1].name == "extract_directions"
    assert tiny_session.activation_report is not None
