import asyncio
import logging
import traceback
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import MagicMock

import aiohttp
import pytest
from aiohttp import web
from yarl import URL

from private_gpt.components.web.web_search.providers import serpapi
from private_gpt.settings.settings import (
    NetworkSettings,
    SerpApiSearchSettings,
    Settings,
)

_KEY = "synthetic-key"
_NO_RESULTS = "Google Light hasn't returned any results for this query."


def _provider(
    api_key: str | None = _KEY, timeout: int = 5, offline: bool = False
) -> serpapi.SerpApiSearchProvider:
    settings = MagicMock(spec=Settings)
    settings.serpapi = SerpApiSearchSettings(api_key=api_key, timeout=timeout)
    settings.server = MagicMock()
    settings.server.network = NetworkSettings(offline_mode=offline)
    return serpapi.SerpApiSearchProvider(settings)


@asynccontextmanager
async def _serve(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> AsyncIterator[None]:
    app = web.Application()
    app.router.add_get("/search.json", handler)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]
    monkeypatch.setattr(serpapi, "_SERPAPI_URL", f"http://127.0.0.1:{port}/search.json")
    try:
        yield
    finally:
        await runner.cleanup()


def _page(numbers: range, has_next: bool = True) -> dict[str, Any]:
    return {
        "search_metadata": {"status": "Success"},
        "organic_results": [
            {
                "position": position,
                "title": f"Result {n}",
                "link": f"https://example.com/{n}",
                "snippet": f"Snippet {n}",
            }
            for position, n in enumerate(numbers, start=1)
        ],
        "serpapi_pagination": {"next": "https://serpapi.com/next"} if has_next else {},
    }


async def test_serpapi_validation():
    await _provider().validate()
    with pytest.raises(ValueError, match="unavailable in offline mode"):
        await _provider(offline=True).validate()
    for api_key in (None, "", "  "):
        with pytest.raises(ValueError, match="API key is not configured"):
            await _provider(api_key=api_key).validate()


async def test_serpapi_sends_request_and_maps_results(monkeypatch):
    requests = []

    async def handler(request):
        requests.append(request)
        return web.json_response(
            {
                "search_metadata": {"status": "Success"},
                "organic_results": [
                    {
                        "title": "Voyager",
                        "link": "https://example.com/voyager",
                        "snippet": "A snippet.",
                        "date": "2 days ago",
                    },
                    {"title": "No link"},
                    {"link": "https://example.com/bare"},
                ],
            }
        )

    async with _serve(monkeypatch, handler):
        results = await _provider().make_query("  Voyager mission  ", 5)

    assert [dict(r.query) for r in requests] == [
        {
            "engine": "google_light",
            "q": "Voyager mission",
            "source": "private-gpt",
            "api_key": _KEY,
        }
    ]
    assert "Authorization" not in requests[0].headers
    assert [(r.idx, r.url, r.title, r.description, r.age) for r in results] == [
        (1, "https://example.com/voyager", "Voyager", "A snippet.", "2 days ago"),
        (2, "https://example.com/bare", "https://example.com/bare", "", None),
    ]


@pytest.mark.parametrize(
    ("num_links", "has_next", "expected_starts", "expected_numbers"),
    [
        (0, True, [], []),
        (3, True, [None], [1, 2, 3]),
        (10, True, [None], list(range(1, 10))),
        (20, True, [None, "10"], list(range(1, 18))),
        (50, True, [None, "10"], list(range(1, 18))),
        (20, False, [None], list(range(1, 10))),
    ],
)
async def test_serpapi_requests_only_the_pages_it_needs(
    monkeypatch, num_links, has_next, expected_starts, expected_numbers
):
    requests = []

    async def handler(request):
        requests.append(request)
        # Nine results per page; the second page repeats the last link of the first.
        first = 9 if "start" in request.query else 1
        return web.json_response(_page(range(first, first + 9), has_next))

    async with _serve(monkeypatch, handler):
        results = await _provider().make_query("Voyager", num_links)

    assert [r.query.get("start") for r in requests] == expected_starts
    assert all(r.query["source"] == "private-gpt" for r in requests)
    assert [r.url for r in results] == [
        f"https://example.com/{n}" for n in expected_numbers
    ]
    assert [r.idx for r in results] == list(range(1, len(results) + 1))


async def test_serpapi_keeps_the_first_rank_of_a_repeated_link(monkeypatch):
    async def handler(request):
        page = _page(range(1, 4))
        page["organic_results"].append(
            {"title": "Repeat", "link": "https://example.com/1"}
        )
        return web.json_response(page)

    async with _serve(monkeypatch, handler):
        results = await _provider().make_query("Voyager", 2)

    assert [r.title for r in results] == ["Result 1", "Result 2"]


async def test_serpapi_no_results_returns_empty_list(monkeypatch):
    async def handler(request):
        return web.json_response(
            {"search_metadata": {"status": "Success"}, "error": _NO_RESULTS}
        )

    async with _serve(monkeypatch, handler):
        assert await _provider().make_query("Voyager", 20) == []


@pytest.mark.parametrize(
    ("status", "body", "error_type", "message", "upstream_text"),
    [
        (
            401,
            '{"error": "Invalid API key."}',
            ValueError,
            r"rejected the API key \(HTTP 401\)",
            "Invalid API key",
        ),
        (
            429,
            '{"error": "Your account has run out of searches."}',
            RuntimeError,
            r"limit reached \(HTTP 429\)",
            "run out of searches",
        ),
        (401, "<html></html>", ValueError, r"rejected the API key \(HTTP 401\)", None),
        (429, "", RuntimeError, r"limit reached \(HTTP 429\)", None),
        (
            400,
            f'{{"error": "Bad URL ?api_key={_KEY}"}}',
            RuntimeError,
            r"failed \(HTTP 400\)",
            "Bad URL",
        ),
        (503, "<html></html>", RuntimeError, r"failed \(HTTP 503\)", None),
        (302, "{}", RuntimeError, r"failed \(HTTP 302\)", None),
        (
            200,
            '{"search_metadata": {"status": "Error"}, "error": "Search failed."}',
            RuntimeError,
            r"failed \(HTTP 200\)",
            "Search failed",
        ),
    ],
)
async def test_serpapi_errors_do_not_expose_the_key(
    monkeypatch, caplog, status, body, error_type, message, upstream_text
):
    caplog.set_level(logging.DEBUG)
    requests = []

    async def handler(request):
        requests.append(request)
        return web.Response(
            status=status, text=body, headers={"Location": "/search.json"}
        )

    async with _serve(monkeypatch, handler):
        with pytest.raises(error_type, match=message) as exc_info:
            await _provider().make_query("Voyager", 20)

    rendered = "".join(traceback.format_exception(exc_info.value))
    assert len(requests) == 1
    assert _KEY not in rendered
    assert _KEY not in caplog.text
    if upstream_text:
        assert upstream_text not in rendered
        assert upstream_text not in caplog.text


async def test_serpapi_timeout_does_not_expose_the_key(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    release = asyncio.Event()

    async def handler(request):
        await release.wait()
        return web.Response()

    async with _serve(monkeypatch, handler):
        try:
            with pytest.raises(TimeoutError, match="SerpApi web search timed out") as e:
                await _provider(timeout=1).make_query("Voyager", 1)
        finally:
            release.set()

    assert _KEY not in "".join(traceback.format_exception(e.value))
    assert _KEY not in caplog.text


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (aiohttp.ConnectionTimeoutError, TimeoutError),
        (aiohttp.InvalidURL, RuntimeError),
    ],
)
async def test_serpapi_replaces_client_errors_that_contain_the_url(
    monkeypatch, raised, expected
):
    def fail(self, url, params, **kwargs):
        raise raised(str(URL(url).with_query(params)))

    monkeypatch.setattr(aiohttp.ClientSession, "get", fail)
    with pytest.raises(expected) as exc_info:
        await _provider().make_query("Voyager", 1)
    assert _KEY not in "".join(traceback.format_exception(exc_info.value))
    assert exc_info.value.__context__ is None
