from typing import Any
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionMessage,
    Choice,
    CompletionUsage,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolCall
from langchain_core.tools import tool
from pydantic import BaseModel

from any_agent import AgentConfig, AgentFramework, AnyAgent
from any_agent.callbacks import Callback, Context
from any_agent.frameworks.langchain import ChatAnyLLM, LangchainAgent
from any_agent.vendor.langchain_any_llm import _convert_message_to_dict


def test_load_langchain_agent_default() -> None:
    model_mock = MagicMock()
    create_mock = MagicMock()
    agent_mock = MagicMock()
    create_mock.return_value = agent_mock
    tool_mock = MagicMock()

    with (
        patch("any_agent.frameworks.langchain.DEFAULT_AGENT_TYPE", create_mock),
        patch("any_agent.frameworks.langchain.DEFAULT_MODEL_TYPE", model_mock),
        patch("langchain_core.tools.tool", tool_mock),
    ):
        AnyAgent.create(
            AgentFramework.LANGCHAIN,
            AgentConfig(model_id="mistral:mistral-small-latest"),
        )

        model_mock.assert_called_once_with(
            model="mistral:mistral-small-latest",
            api_base=None,
            api_key=None,
            model_kwargs={},
        )
        create_mock.assert_called_once_with(
            name="any_agent",
            model=model_mock.return_value,
            tools=[],
            prompt=None,
        )


def test_load_langchain_agent_missing() -> None:
    with patch("any_agent.frameworks.langchain.langchain_available", False):
        with pytest.raises(ImportError):
            AnyAgent.create(
                AgentFramework.LANGCHAIN,
                AgentConfig(model_id="mistral:mistral-small-latest"),
            )


def test_run_langchain_agent_custom_args() -> None:
    create_mock = MagicMock()
    agent_mock = AsyncMock()
    agent_mock.ainvoke.return_value = MagicMock()
    create_mock.return_value = agent_mock

    with (
        patch("any_agent.frameworks.langchain.DEFAULT_AGENT_TYPE", create_mock),
        patch("any_agent.frameworks.langchain.DEFAULT_MODEL_TYPE"),
        patch("langchain_core.tools.tool"),
    ):
        agent = AnyAgent.create(
            AgentFramework.LANGCHAIN,
            AgentConfig(model_id="mistral:mistral-small-latest"),
        )
        agent.run("foo", debug=True)
        agent_mock.ainvoke.assert_called_once_with(
            {"messages": [("user", "foo")]}, debug=True, config={"callbacks": [ANY]}
        )


class SampleOutput(BaseModel):
    answer: str
    confidence: float


@pytest.mark.parametrize(
    ("api_base", "api_key", "model_args"),
    [
        (None, None, {}),
        ("https://proxy.example/v1", "test-key", {}),
        (
            "https://proxy.example/v1",
            "test-key",
            {
                "model": "openai:other",
                "api_base": "https://other.example/v1",
                "api_key": "other-test-key",
                "temperature": 0.2,
                "frequency_penalty": 0.1,
                "tools": [],
                "tool_choice": "none",
            },
        ),
    ],
)
def test_structured_output_without_tools(
    api_base: str | None, api_key: str | None, model_args: dict[str, Any]
) -> None:
    """The structured follow-up uses the graph's model and route without its tools."""
    callback_params: list[dict[str, Any]] = []

    class CaptureFollowUp(Callback):
        def before_llm_call(
            self, context: Context, *args: Any, **kwargs: Any
        ) -> Context:
            if "response_format" in kwargs:
                callback_params.append(kwargs)
            return context

    config = AgentConfig(
        model_id="openai:gpt-4o-mini",
        output_type=SampleOutput,
        api_base=api_base,
        api_key=api_key,
        model_args=model_args,
        callbacks=[CaptureFollowUp()],
    )
    agent: LangchainAgent = AnyAgent.create(AgentFramework.LANGCHAIN, config)  # type: ignore[assignment]

    def create_mock_response(content: str) -> ChatCompletion:
        return ChatCompletion(
            id="chatcmpl-test",
            choices=[
                Choice(
                    finish_reason="stop",
                    index=0,
                    message=ChatCompletionMessage(content=content, role="assistant"),
                )
            ],
            created=1747157127,
            model="gpt-4o-mini",
            object="chat.completion",
        )

    with patch("any_agent.frameworks.langchain.acompletion") as mock_acompletion:
        mock_acompletion.side_effect = [
            create_mock_response("Initial response"),
            create_mock_response('{"answer": "Structured answer", "confidence": 0.95}'),
        ]
        agent.run("Test question")

        first, follow_up = mock_acompletion.await_args_list
        assert len(callback_params) == 1
        assert "api_key" not in callback_params[0]
        assert "api_base" not in callback_params[0]
        call_args = follow_up.kwargs
        for key in ("model", "api_base", "api_key", "temperature", "frequency_penalty"):
            assert call_args.get(key) == first.kwargs.get(key)
        assert call_args["messages"][-2]["content"] == "Initial response"
        assert "tools" not in call_args
        assert "tool_choice" not in call_args
        assert call_args["response_format"] == SampleOutput


async def test_call_model_keeps_explicit_route_separate() -> None:
    agent = LangchainAgent(
        AgentConfig(model_id="openai:gpt-4o-mini", api_key="test-key")
    )
    with patch("any_agent.frameworks.langchain.acompletion") as complete:
        complete.return_value = ChatCompletion(
            id="test",
            choices=[],
            created=0,
            model="gpt-4o-mini",
            object="chat.completion",
        )
        await agent.call_model(api_base="https://other.example/v1", messages=[])

    request = complete.await_args
    assert request is not None
    assert request.kwargs["api_base"] == "https://other.example/v1"
    assert "api_key" not in request.kwargs


def test_chat_anyllm_create_message_dicts() -> None:
    """Test that ChatAnyLLM properly converts Langchain messages to API format with correct parameters."""
    chat_model = ChatAnyLLM(
        model="gpt-4o",
        api_key="test-key",
        api_base="https://test.com",
        model_kwargs={"temperature": 0.7, "max_tokens": 100},
    )

    messages = [
        SystemMessage(content="You are a helpful assistant"),
        HumanMessage(content="Hello"),
        AIMessage(
            content="Hi there!",
            tool_calls=[
                ToolCall(id="call_1", name="get_weather", args={"location": "NYC"})
            ],
        ),
    ]

    message_dicts = [_convert_message_to_dict(m) for m in messages]
    params = chat_model._create_params(stop=["END"])

    assert len(message_dicts) == 3
    assert message_dicts[0] == {
        "role": "system",
        "content": "You are a helpful assistant",
    }
    assert message_dicts[1] == {"role": "user", "content": "Hello"}
    assert message_dicts[2]["role"] == "assistant"
    assert message_dicts[2]["content"] == "Hi there!"
    assert "tool_calls" in message_dicts[2]
    assert message_dicts[2]["tool_calls"][0]["function"]["name"] == "get_weather"

    assert params["model"] == "gpt-4o"
    assert params["api_key"] == "test-key"
    assert params["api_base"] == "https://test.com"
    assert params["temperature"] == 0.7
    assert params["max_tokens"] == 100
    assert params["stop"] == ["END"]


def test_chat_anyllm_create_chat_result() -> None:
    """Test that ChatAnyLLM properly converts API responses to Langchain format with token usage."""
    chat_model = ChatAnyLLM(
        model="gpt-4o",
        api_key=None,
        api_base=None,
        model_kwargs={},
    )

    response = ChatCompletion(
        id="chatcmpl-123",
        choices=[
            Choice(
                finish_reason="stop",
                index=0,
                message=ChatCompletionMessage(
                    content="This is a test response",
                    role="assistant",
                ),
            )
        ],
        created=1234567890,
        model="gpt-4o",
        object="chat.completion",
        usage=CompletionUsage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        ),
    )

    result = chat_model._create_chat_result(response)

    assert len(result.generations) == 1
    generation = result.generations[0]
    assert generation.message.content == "This is a test response"
    assert isinstance(generation.message, AIMessage)
    assert generation.generation_info is not None
    assert generation.generation_info["finish_reason"] == "stop"

    assert generation.message.usage_metadata is not None
    assert generation.message.usage_metadata["input_tokens"] == 10
    assert generation.message.usage_metadata["output_tokens"] == 5
    assert generation.message.usage_metadata["total_tokens"] == 15

    assert result.llm_output is not None
    assert result.llm_output["model"] == "gpt-4o"
    assert result.llm_output["token_usage"] is not None
    assert result.llm_output["token_usage"].prompt_tokens == 10


def test_chat_anyllm_bind_tools() -> None:
    """Test that ChatAnyLLM properly binds tools and converts them to OpenAI format."""

    @tool
    def get_weather(location: str) -> str:
        """Get the weather for a location."""
        return f"Weather in {location}"

    @tool
    def calculate(expression: str) -> float:
        """Calculate a mathematical expression."""
        return 42.0

    chat_model = ChatAnyLLM(
        model="gpt-4o",
        api_key=None,
        api_base=None,
        model_kwargs={},
    )

    bound_model = chat_model.bind_tools([get_weather, calculate], tool_choice="auto")
    assert hasattr(bound_model, "kwargs")
    assert "tools" in bound_model.kwargs
    assert "tool_choice" in bound_model.kwargs
    assert bound_model.kwargs["tool_choice"] == "auto"

    tools = bound_model.kwargs["tools"]
    assert len(tools) == 2
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "get_weather"
    assert "location" in tools[0]["function"]["parameters"]["properties"]
    assert tools[1]["function"]["name"] == "calculate"
