"""SelectBestLinks (the best_links processor) with fake scraper, LLM and
summaries: plain data in, the selected results out.

The fakes count one token per word, call a page relevant when it holds
``REL``, and scrape each URL after the delay given for it.
"""

import asyncio
from types import SimpleNamespace

import pytest

from private_gpt.components.llm.tokenizers.tokenizer_base import TokenizedInput
from private_gpt.components.web.web_search.models import WebSearchResult
from private_gpt.components.web.web_search.processors.select_best_links import (
    SelectBestLinks,
)
from private_gpt.settings.settings import WebSearchParams


def _tokenize(texts, images=None, audios=None) -> TokenizedInput:
    return TokenizedInput([0] * len(texts.split()))


class _Scraper:
    is_initialized = True

    def __init__(self, pages: dict[str, str], delays: dict[str, float]) -> None:
        self._pages = pages
        self._delays = delays

    async def scrape_max_compress(self, url: str) -> SimpleNamespace:
        await asyncio.sleep(self._delays.get(url, 0))
        return SimpleNamespace(markdown_content=self._pages[url], favicon_url=None)


class _Llm:
    async def astructured_predict(self, output_cls, prompt, llm_kwargs=None):
        return output_cls(relevant="REL" in prompt.template)


class _LlmComponent:
    def metadata(self, model_id):
        return SimpleNamespace(context_window=1000)

    def get_config(self, model_id):
        return SimpleNamespace(context_window=100000)

    def get_llm(self, model_id):
        return _Llm()

    def get_tokenizer(self, model_id):
        return _tokenize


class _SummaryBuilder:
    def __init__(self, error: Exception | None = None) -> None:
        self._error = error

    def build(self, texts, timeout):
        error = self._error

        class _Workflow:
            async def run_summary(self, model_id, prompt, stream):
                if error is not None:
                    raise error
                return [SimpleNamespace(text="short summary")]

        return _Workflow()


def _processor(
    params: WebSearchParams,
    pages: dict[str, str],
    delays: dict[str, float] | None = None,
    summary_error: Exception | None = None,
    mode: str = "fast",
) -> SelectBestLinks:
    web_search = SimpleNamespace(
        mode_quality=mode,
        fast_params=params,
        accurate_params=params,
        context_token=None,
        num_links=20,
    )
    return SelectBestLinks(
        SimpleNamespace(web_search=web_search),  # type: ignore[arg-type]
        _Scraper(pages, delays or {}),  # type: ignore[arg-type]
        _LlmComponent(),  # type: ignore[arg-type]
        _SummaryBuilder(summary_error),  # type: ignore[arg-type]
    )


def _results(pages: dict[str, str]) -> list[WebSearchResult]:
    return [
        WebSearchResult(idx=index, title=f"t{index}", url=url, description="d")
        for index, url in enumerate(pages)
    ]


async def test_cancelling_the_caller_propagates() -> None:
    # The selection worker ends the wait by cancelling itself; a cancellation
    # of the caller (a client disconnect) must still reach it, not return the
    # best-effort list as if the search had finished.
    pages = {"u0": "REL a", "u1": "REL b", "u2": "REL c"}
    params = WebSearchParams(
        max_timeout_seconds=30,
        num_references=3,
        num_concurrent_consumers=2,
        max_parallel_summary=1,
        index_weight=0,
        token_weight=1,
        token_exponent_penalty=4,
    )
    processor = _processor(params, pages, delays={"u2": 5.0})
    search = asyncio.create_task(processor.process_results("q", _results(pages)))
    await asyncio.sleep(0.2)

    search.cancel()

    with pytest.raises(asyncio.CancelledError):
        await search
