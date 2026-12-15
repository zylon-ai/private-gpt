"""An empty model answer gives an empty summary, not llama-index's placeholder.

Every partial summary is dropped when the model answers nothing; the reduce
over no nodes then returned the synthesizer's default "Empty Response", a
non-empty text that callers (web search's best_links) took as the page's
summary (native port BUG-47). With no partials there is nothing to reduce.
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
from llama_index.core.base.response.schema import Response
from llama_index.core.llms.custom import CustomLLM
from pydantic import Field

from private_gpt.components.workflows.others.summary_query_engine import (
    SummaryQueryEngine,
)
from private_gpt.components.workflows.others.summary_retriever import (
    InMemoryRetriever,
)


class EmptyAnswerLLM(CustomLLM):
    calls: list[str] = Field(default_factory=list)

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(context_window=8192, num_output=256, is_chat_model=True)

    def complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        self.calls.append(prompt)
        return CompletionResponse(text="")

    def stream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseGen:
        raise NotImplementedError

    def chat(self, messages: Any, **kwargs: Any) -> ChatResponse:
        self.calls.append(str(messages))
        return ChatResponse(message=ChatMessage(role=MessageRole.ASSISTANT, content=""))

    async def achat(self, messages: Any, **kwargs: Any) -> ChatResponse:
        return self.chat(messages, **kwargs)


def _engine(llm: EmptyAnswerLLM) -> SummaryQueryEngine:
    return SummaryQueryEngine.from_args(
        retriever=InMemoryRetriever.from_texts(["A page about solar panels."]),
        llm=llm,
    )


async def test_async_empty_answer_gives_an_empty_summary() -> None:
    llm = EmptyAnswerLLM(calls=[])
    response = await _engine(llm).aquery(QueryBundle(query_str="Summarize"))

    assert isinstance(response, Response)
    assert response.response == ""
    assert len(llm.calls) == 1


def test_sync_empty_answer_gives_an_empty_summary() -> None:
    llm = EmptyAnswerLLM(calls=[])
    response = _engine(llm).query(QueryBundle(query_str="Summarize"))

    assert isinstance(response, Response)
    assert response.response == ""
    assert len(llm.calls) == 1
