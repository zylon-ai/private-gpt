from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.llms.llm import ToolSelection

from private_gpt.components.llm.custom.openai import PatchedOpenAILLM


def _llm() -> PatchedOpenAILLM:
    return PatchedOpenAILLM(
        model="gpt-4o-mini",
        api_base="http://localhost:1/v1",
        api_key="test",
        reuse_client=False,
    )


def _assistant_with_tool_call() -> ChatMessage:
    return ChatMessage(
        role=MessageRole.ASSISTANT,
        content="",
        additional_kwargs={
            "tool_calls": [
                ToolSelection(
                    tool_id="call_1",
                    tool_name="knowledge_search",
                    tool_kwargs={"query": "backup window"},
                )
            ]
        },
    )


def test_normalizing_keeps_the_history_message_unchanged() -> None:
    # The chat history is normalized again on every tool round: the stored
    # message must keep its ToolSelection, or the next round reads the OpenAI
    # form where it expects ToolSelection ("tool_id: Field required").
    message = _assistant_with_tool_call()

    normalized = _llm()._normalize_chat_messages([message])

    assert isinstance(message.additional_kwargs["tool_calls"][0], ToolSelection)
    sent = normalized[0].additional_kwargs["tool_calls"][0]
    assert sent.id == "call_1"
    assert sent.function.name == "knowledge_search"


def test_normalizing_twice_gives_the_same_request() -> None:
    message = _assistant_with_tool_call()
    llm = _llm()

    first = llm._normalize_chat_messages([message])
    second = llm._normalize_chat_messages([message])

    assert first[0].additional_kwargs == second[0].additional_kwargs
