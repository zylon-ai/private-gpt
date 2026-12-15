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
    """Summaries take ``delay`` seconds; a text holding ``FAIL`` raises."""

    def __init__(self, delay: float = 0) -> None:
        self._delay = delay

    def build(self, texts, timeout):
        delay = self._delay

        class _Workflow:
            async def run_summary(self, model_id, prompt, stream):
                await asyncio.sleep(delay)
                if "FAIL" in texts[0]:
                    raise RuntimeError("summary failed")
                return [SimpleNamespace(text="short summary")]

        return _Workflow()


def _processor(
    params: WebSearchParams,
    pages: dict[str, str],
    delays: dict[str, float] | None = None,
    summary_delay: float = 0,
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
        _SummaryBuilder(summary_delay),  # type: ignore[arg-type]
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


def _page(marker: str, words: int) -> str:
    return " ".join([marker, *["w"] * (words - 1)])


# Context window 1000: the budget is 900 tokens, 300 per reference. Pages of
# about 500 tokens need a summary, and two of them never fit together: a
# selection of three needs at least two summaries. Without them the search
# waits its max_timeout_seconds (10), which the tests' 5 seconds catch.
_SUMMARISING = WebSearchParams(
    max_timeout_seconds=10,
    num_references=3,
    num_concurrent_consumers=3,
    max_parallel_summary=1,
    index_weight=0,
    token_weight=1,
    token_exponent_penalty=4,
)


async def test_pages_of_equal_priority_are_all_summarised() -> None:
    # Three pages with the same token count wait while the only summary
    # worker is busy: taking one from the queue compares the others, which
    # must never compare the results themselves.
    pages = {
        "u0": _page("REL", 500),
        "u1": _page("REL", 500),
        "u2": _page("REL", 500),
        "u3": _page("REL", 500),
    }
    params = _SUMMARISING.model_copy(update={"num_concurrent_consumers": 4})
    processor = _processor(
        params, pages, delays={"u1": 0.05, "u2": 0.1, "u3": 0.15}, summary_delay=0.3
    )

    selected = await asyncio.wait_for(
        processor.process_results("q", _results(pages)), timeout=5
    )

    assert len(selected) == 3
    summarised = [r for r in selected if r.content == "short summary"]
    assert len(summarised) >= 2


async def test_a_failed_summary_leaves_its_page_and_summarises_the_others() -> None:
    pages = {
        "u0": _page("REL FAIL", 500),
        "u1": _page("REL", 501),
        "u2": _page("REL", 502),
    }
    processor = _processor(
        _SUMMARISING, pages, delays={"u1": 0.05, "u2": 0.1}, summary_delay=0.05
    )

    selected = await asyncio.wait_for(
        processor.process_results("q", _results(pages)), timeout=5
    )

    contents = {result.url: result.content for result in selected}
    assert contents["u1"] == contents["u2"] == "short summary"
    assert contents["u0"] == pages["u0"]


async def test_accurate_mode_selects_only_scraped_relevant_pages() -> None:
    # Rank mode (index_weight > 0) prefers the search rank, among the pages
    # that were scraped and judged relevant: never one still being scraped
    # (u0) or one judged not relevant (u1).
    pages = {
        "u0": "REL slow",
        "u1": "nothing here",
        "u2": "REL two",
        "u3": "REL three",
    }
    params = WebSearchParams(
        max_timeout_seconds=10,
        num_references=2,
        num_concurrent_consumers=4,
        max_parallel_summary=1,
        index_weight=1,
        token_weight=1,
        token_exponent_penalty=4,
    )
    processor = _processor(params, pages, delays={"u0": 3.0}, mode="accurate")

    selected = await asyncio.wait_for(
        processor.process_results("q", _results(pages)), timeout=2
    )

    assert [result.url for result in selected] == ["u2", "u3"]
    assert all(result.is_relevant and result.content for result in selected)
