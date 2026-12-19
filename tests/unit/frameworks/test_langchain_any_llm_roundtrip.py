"""Round-trip tests for the vendored any-llm/LangChain message converters.

Issue #967: thinking models (Kimi, DeepSeek) reject the second request of a
tool loop when `reasoning_content` is dropped from the assistant turn, and
any-llm's `extra_content` (DeepSeek reasoning, Anthropic signatures) must
survive the LangChain round trip as well.
"""

from typing import Any

import pytest
from langchain_core.messages import AIMessage

from any_agent.vendor.langchain_any_llm import (
    _convert_dict_to_message,
    _convert_message_to_dict,
)

PROVIDER_ASSISTANT_DICT: dict[str, Any] = {
    "content": "",
    "role": "assistant",
    "reasoning_content": "the user asks about weather; call the tool",
    "extra_content": {"anthropic": {"signature": "sig-1"}},
    "tool_calls": [
        {
            "type": "function",
            "id": "call_1",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
            "extra_content": {"anthropic": {"signature": "sig-tool-1"}},
        }
    ],
}


def test_reasoning_content_survives_the_round_trip() -> None:
    message = _convert_dict_to_message(PROVIDER_ASSISTANT_DICT)
    assert message.additional_kwargs["reasoning_content"] == (
        "the user asks about weather; call the tool"
    )
    wire = _convert_message_to_dict(message)
    assert wire["reasoning_content"] == "the user asks about weather; call the tool"


def test_message_and_tool_call_extra_content_survive_the_round_trip() -> None:
    message = _convert_dict_to_message(PROVIDER_ASSISTANT_DICT)
    wire = _convert_message_to_dict(message)
    assert wire["extra_content"] == {"anthropic": {"signature": "sig-1"}}
    assert wire["tool_calls"][0]["extra_content"] == {
        "anthropic": {"signature": "sig-tool-1"}
    }


def test_tool_call_extras_follow_ids_when_parsed_calls_are_reordered() -> None:
    first = PROVIDER_ASSISTANT_DICT["tool_calls"][0]
    second = {
        **first,
        "id": "call_2",
        "extra_content": {"anthropic": {"signature": "sig-tool-2"}},
    }
    message = _convert_dict_to_message(
        {**PROVIDER_ASSISTANT_DICT, "tool_calls": [first, second]}
    )
    assert isinstance(message, AIMessage)
    message.tool_calls.reverse()

    calls = _convert_message_to_dict(message)["tool_calls"]
    assert [(call["id"], call["extra_content"]) for call in calls] == [
        ("call_2", second["extra_content"]),
        ("call_1", first["extra_content"]),
    ]


def test_single_tool_call_without_an_id_keeps_its_extras() -> None:
    call = PROVIDER_ASSISTANT_DICT["tool_calls"][0].copy()
    del call["id"]
    message = _convert_dict_to_message(
        {**PROVIDER_ASSISTANT_DICT, "tool_calls": [call]}
    )

    calls = _convert_message_to_dict(message)["tool_calls"]
    assert calls[0]["extra_content"] == call["extra_content"]


@pytest.mark.parametrize(
    ("call_id", "raw_count", "parsed_count"),
    [(None, 2, 2), ("duplicate", 2, 1), ("duplicate", 1, 2)],
)
def test_ambiguous_tool_calls_do_not_share_provider_extras(
    call_id: str | None, raw_count: int, parsed_count: int
) -> None:
    raw = {**PROVIDER_ASSISTANT_DICT["tool_calls"][0], "id": call_id}
    message = AIMessage(
        content="",
        tool_calls=[
            {"name": "get_weather", "args": {}, "id": call_id, "type": "tool_call"}
            for _ in range(parsed_count)
        ],
        additional_kwargs={"tool_calls": [raw] * raw_count},
    )

    calls = _convert_message_to_dict(message)["tool_calls"]
    assert len(calls) == parsed_count
    assert all("extra_content" not in item for item in calls)


@pytest.mark.parametrize("raw_calls", [None, [None]])
def test_parsed_tool_calls_survive_invalid_raw_calls(
    raw_calls: list[None] | None,
) -> None:
    message = AIMessage(
        content="",
        tool_calls=[
            {"name": "get_time", "args": {}, "id": "call_1", "type": "tool_call"}
        ],
        additional_kwargs={"tool_calls": raw_calls},
    )

    calls = _convert_message_to_dict(message)["tool_calls"]
    assert calls == [
        {
            "type": "function",
            "id": "call_1",
            "function": {"name": "get_time", "arguments": "{}"},
        }
    ]


def test_tool_call_shape_is_unchanged_without_extras() -> None:
    plain = {
        "content": "",
        "role": "assistant",
        "tool_calls": [
            {
                "type": "function",
                "id": "call_1",
                "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
            }
        ],
    }
    message = _convert_dict_to_message(plain)
    wire = _convert_message_to_dict(message)
    assert wire["tool_calls"] == [
        {
            "type": "function",
            "id": "call_1",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        }
    ]
    assert "reasoning_content" not in wire
    assert "extra_content" not in wire
