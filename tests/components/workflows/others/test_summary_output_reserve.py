"""The summary's repack reserves the output each call asks for.

Chunks were packed for the model's own num_output (1024 for openailike) while
every call asked max_tokens=4096, so prompt + max_tokens could exceed the
context window, which an OpenAI-compatible server refuses (native port
BUG-48).
"""

from typing import Any

from llama_index.core import QueryBundle
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    CompletionResponse,
    CompletionResponseGen,
    LLMMetadata,
    MessageRole,
)
from llama_index.core.llms.custom import CustomLLM
from pydantic import Field

from private_gpt.components.workflows.others.summary_query_engine import (
    SummaryQueryEngine,
)
from private_gpt.components.workflows.others.summary_retriever import (
    InMemoryRetriever,
)

CONTEXT_WINDOW = 8192
MAX_TOKENS = 4096


def word_tokenizer(text: str) -> list[str]:
    return text.split()


class RecordingLLM(CustomLLM):
    # (prompt tokens, max_tokens) of every call.
    calls: list[tuple[int, int]] = Field(default_factory=list)

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=CONTEXT_WINDOW, num_output=1024, is_chat_model=True
        )

    def complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        raise NotImplementedError

    def stream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseGen:
        raise NotImplementedError

    def chat(self, messages: Any, **kwargs: Any) -> ChatResponse:
        prompt_tokens = sum(
            len(word_tokenizer(message.content or "")) for message in messages
        )
        self.calls.append((prompt_tokens, kwargs["max_tokens"]))
        return ChatResponse(
            message=ChatMessage(role=MessageRole.ASSISTANT, content="short summary")
        )

    async def achat(self, messages: Any, **kwargs: Any) -> ChatResponse:
        return self.chat(messages, **kwargs)


async def test_every_call_fits_the_context_window() -> None:
    llm = RecordingLLM(calls=[])
    text = " ".join(f"word{i}" for i in range(7000))
    engine = SummaryQueryEngine.from_args(
        retriever=InMemoryRetriever.from_texts([text]),
        llm=llm,
        tokenizer=word_tokenizer,
        llm_kwargs={"max_tokens": MAX_TOKENS},
    )

    await engine.aquery(QueryBundle(query_str="Summarize"))

    assert llm.calls
    for prompt_tokens, max_tokens in llm.calls:
        assert max_tokens == MAX_TOKENS
        assert prompt_tokens + max_tokens <= CONTEXT_WINDOW
