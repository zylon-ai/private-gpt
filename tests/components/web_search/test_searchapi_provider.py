from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import MagicMock

import pytest
from aiohttp import web

from private_gpt.components.web.web_search.providers import searchapi
from private_gpt.settings.settings import (
    NetworkSettings,
    SearchApiSearchSettings,
    Settings,
)


def _provider(
    api_key: str | None = "test-key", timeout: int = 5, offline: bool = False
) -> searchapi.SearchApiSearchProvider:
    settings = MagicMock(spec=Settings)
    settings.searchapi = SearchApiSearchSettings(api_key=api_key, timeout=timeout)
    settings.server = MagicMock()
    settings.server.network = NetworkSettings(offline_mode=offline)
    return searchapi.SearchApiSearchProvider(settings)


def _hit(n: int, **extra: Any) -> dict[str, Any]:
    return {
        "position": n,
        "title": f"Result {n}",
        "link": f"https://example.com/{n}",
        "domain": "example.com",
        "snippet": f"Snippet {n}",
        **extra,
    }


def _pagination(page: int) -> dict[str, Any]:
    return {"current": page, "next": f"https://www.google.com/search?start={page * 10}"}


@asynccontextmanager
async def _serve(
    monkeypatch: pytest.MonkeyPatch, handler: Any
) -> AsyncIterator[list[web.Request]]:
    requests: list[web.Request] = []

    async def record(request: web.Request) -> web.StreamResponse:
        requests.append(request)
        return await handler(request)

    app = web.Application()
    app.router.add_get("/api/v1/search", record)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]
    monkeypatch.setattr(
        searchapi, "_SEARCHAPI_URL", f"http://127.0.0.1:{port}/api/v1/search"
    )
    try:
        yield requests
    finally:
        await runner.cleanup()


async def test_searchapi_validation_respects_offline_mode():
    with pytest.raises(ValueError, match="unavailable in offline mode"):
        await _provider(offline=True).validate()


@pytest.mark.parametrize("api_key", [None, "", "   "])
async def test_searchapi_validation_requires_api_key(api_key):
    with pytest.raises(ValueError, match="API key is not configured"):
        await _provider(api_key=api_key).validate()


async def test_searchapi_rejects_empty_query():
    with pytest.raises(ValueError, match="cannot be empty"):
        await _provider().make_query("   ", 5)


async def test_searchapi_maps_organic_results(monkeypatch):
    async def handler(request: web.Request) -> web.Response:
        return web.json_response(
            {
                "search_metadata": {"status": "Success"},
                "organic_results": [
                    _hit(1, date="Jun 27, 2013"),
                    _hit(2, title=None),
                    {"position": 3, "title": "No link"},
                ],
            }
        )

    async with _serve(monkeypatch, handler) as requests:
        results = await _provider().make_query("  voyager  ", 5)

    assert len(requests) == 1
    request = requests[0]
    assert request.headers["Authorization"] == "Bearer test-key"
    assert request.headers["User-Agent"] == "PrivateGPT"
    assert dict(request.query) == {"engine": "google", "q": "voyager", "page": "1"}
    assert [(r.idx, r.title, r.url, r.description, r.age) for r in results] == [
        (1, "Result 1", "https://example.com/1", "Snippet 1", "Jun 27, 2013"),
        (2, "https://example.com/2", "https://example.com/2", "Snippet 2", None),
    ]


async def test_searchapi_keeps_google_redirect_links(monkeypatch):
    goto = "https://www.google.com/goto?url=CAESabc"

    async def handler(request: web.Request) -> web.Response:
        return web.json_response(
            {"organic_results": [_hit(1, link=goto, domain="www.inforum.com")]}
        )

    async with _serve(monkeypatch, handler):
        results = await _provider().make_query("voyager", 5)

    assert [r.url for r in results] == [goto]


async def test_searchapi_trims_to_num_links_without_sending_num(monkeypatch):
    async def handler(request: web.Request) -> web.Response:
        return web.json_response({"organic_results": [_hit(n) for n in range(1, 11)]})

    async with _serve(monkeypatch, handler) as requests:
        results = await _provider().make_query("voyager", 3)

    assert [r.idx for r in results] == [1, 2, 3]
    assert len(requests) == 1
    assert "num" not in requests[0].query


async def test_searchapi_fetches_next_pages_until_num_links(monkeypatch):
    async def handler(request: web.Request) -> web.Response:
        page = int(request.query["page"])
        start = (page - 1) * 8 + 1
        hits = [_hit(n) for n in range(start, start + 8)]
        # A repeated hit from the previous page is not returned twice.
        if page > 1:
            hits.append(_hit(start - 1))
        return web.json_response(
            {"organic_results": hits, "pagination": _pagination(page)}
        )

    async with _serve(monkeypatch, handler) as requests:
        results = await _provider().make_query("voyager", 20)

    assert [r.query["page"] for r in requests] == ["1", "2", "3"]
    assert len(results) == 20
    assert len({r.url for r in results}) == 20
    assert [r.idx for r in results] == list(range(1, 21))


async def test_searchapi_stops_when_a_page_has_nothing_new(monkeypatch):
    async def handler(request: web.Request) -> web.Response:
        page = int(request.query["page"])
        return web.json_response(
            {"organic_results": [_hit(1), _hit(2)], "pagination": _pagination(page)}
        )

    async with _serve(monkeypatch, handler) as requests:
        results = await _provider().make_query("voyager", 10)

    assert len(requests) == 2
    assert [r.url for r in results] == [
        "https://example.com/1",
        "https://example.com/2",
    ]


async def test_searchapi_stops_without_a_next_page(monkeypatch):
    async def handler(request: web.Request) -> web.Response:
        return web.json_response(
            {"organic_results": [_hit(1), _hit(2)], "pagination": {"current": 1}}
        )

    async with _serve(monkeypatch, handler) as requests:
        results = await _provider().make_query("voyager", 10)

    assert len(requests) == 1
    assert len(results) == 2


@pytest.mark.parametrize(
    "body",
    [
        {"error": "Google didn't return any results."},
        {"search_metadata": {"status": "Success"}},
    ],
)
async def test_searchapi_zero_results_is_empty(monkeypatch, body):
    async def handler(request: web.Request) -> web.Response:
        return web.json_response(body)

    async with _serve(monkeypatch, handler) as requests:
        assert await _provider().make_query("zzzz", 10) == []

    assert len(requests) == 1


async def test_searchapi_other_error_on_200_fails(monkeypatch):
    async def handler(request: web.Request) -> web.Response:
        return web.json_response({"error": "Something went wrong."})

    async with _serve(monkeypatch, handler):
        with pytest.raises(RuntimeError, match="Something went wrong"):
            await _provider().make_query("voyager", 5)


async def test_searchapi_invalid_key(monkeypatch):
    async def handler(request: web.Request) -> web.Response:
        return web.json_response({"error": "Invalid API key."}, status=401)

    async with _serve(monkeypatch, handler):
        with pytest.raises(ValueError, match="rejected the API key"):
            await _provider().make_query("voyager", 5)


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (429, '{"error": "Rate limit exceeded."}'),
        (500, "<html>Internal error</html>"),
    ],
)
async def test_searchapi_http_errors(monkeypatch, status, body):
    async def handler(request: web.Request) -> web.Response:
        return web.Response(status=status, text=body)

    async with _serve(monkeypatch, handler):
        with pytest.raises(RuntimeError, match=f"failed \\({status}\\)"):
            await _provider().make_query("voyager", 5)


async def test_searchapi_does_not_follow_redirects(monkeypatch):
    async def handler(request: web.Request) -> web.Response:
        raise web.HTTPFound("https://example.com/elsewhere")

    async with _serve(monkeypatch, handler):
        with pytest.raises(RuntimeError, match="failed \\(302\\)"):
            await _provider().make_query("voyager", 5)


async def test_searchapi_offline_mode_makes_no_request(monkeypatch):
    async def handler(request: web.Request) -> web.Response:
        return web.json_response({"organic_results": [_hit(1)]})

    async with _serve(monkeypatch, handler) as requests:
        with pytest.raises(ValueError, match="offline mode"):
            await _provider(offline=True).make_query("voyager", 5)

    assert requests == []
