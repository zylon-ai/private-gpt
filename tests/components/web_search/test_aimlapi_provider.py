from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import MagicMock
from urllib.parse import urlsplit

import pytest
from aiohttp import web

from private_gpt.components.web.web_search.providers import aimlapi
from private_gpt.settings.settings import (
    AimlapiSearchSettings,
    NetworkSettings,
    Settings,
)

_KEY = "synthetic-key"


def _provider(
    api_key: str | None = _KEY, timeout: int = 5, offline: bool = False
) -> aimlapi.AimlapiSearchProvider:
    settings = MagicMock(spec=Settings)
    settings.aimlapi = AimlapiSearchSettings(api_key=api_key, timeout=timeout)
    settings.server = MagicMock()
    settings.server.network = NetworkSettings(offline_mode=offline)
    return aimlapi.AimlapiSearchProvider(settings)


@asynccontextmanager
async def _serve(handler: Any) -> AsyncIterator[str]:
    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        yield f"http://127.0.0.1:{runner.addresses[0][1]}/v1/tools"
    finally:
        await runner.cleanup()


def _completed(results: list[dict]) -> dict:
    return {
        "id": "run-1",
        "tool": "web/search",
        "status": "completed",
        "is_error": False,
        "output": {"results": results},
    }


def test_aimlapi_key_is_bound_to_the_toolbox_host():
    parts = urlsplit(aimlapi._BASE_URL)
    assert (parts.scheme, parts.hostname, parts.port) == (
        "https",
        "tools.aimlapi.com",
        None,
    )


async def test_aimlapi_validation_requires_key_and_network():
    with pytest.raises(ValueError, match="key is not configured"):
        await _provider(api_key="  ").validate()
    with pytest.raises(ValueError, match="unavailable in offline mode"):
        await _provider(offline=True).validate()
    await _provider().validate()


async def test_aimlapi_search_runs_web_search_tool_and_maps_results(monkeypatch):
    requests = []
    hits = [
        {
            "url": "https://example.com/voyager",
            "title": "Voyager",
            "snippet": "Interstellar space.",
            "published_at": "2026-01-01",
        },
        {"url": "https://example.com/untitled", "title": "", "snippet": "No title"},
    ]

    async def handler(request):
        requests.append(
            (request.method, request.path, request.headers, await request.json())
        )
        return web.json_response(_completed(hits))

    async with _serve(handler) as url:
        monkeypatch.setattr(aimlapi, "_BASE_URL", url)
        results = await _provider().make_query("  Voyager mission  ", 50)

    [(method, path, headers, body)] = requests
    assert (method, path) == ("POST", "/v1/tools/run")
    assert headers["Authorization"] == f"Bearer {_KEY}"
    assert body["tool"] == "web/search"
    assert body["input"] == {"query": "Voyager mission", "max_results": 20}
    assert body["max_cost_usd"] == 0.05
    assert [(r.idx, r.title, r.url, r.description, r.age) for r in results] == [
        (1, "Voyager", hits[0]["url"], "Interstellar space.", "2026-01-01"),
        (2, hits[1]["url"], hits[1]["url"], "No title", None),
    ]


async def test_aimlapi_search_polls_queued_run_on_same_origin(monkeypatch):
    seen = []

    async def handler(request):
        seen.append((request.method, request.raw_path))
        if request.method == "POST":
            return web.json_response(
                {"id": "../../evil run", "status": "queued", "next_poll_hint_ms": 1},
                status=202,
            )
        return web.json_response(_completed([{"url": "https://example.com/"}]))

    async with _serve(handler) as url:
        monkeypatch.setattr(aimlapi, "_BASE_URL", url)
        results = await _provider().make_query("query", 3)

    assert seen == [
        ("POST", "/v1/tools/run"),
        ("GET", "/v1/tools/runs/..%2F..%2Fevil%20run"),
    ]
    assert [r.url for r in results] == ["https://example.com/"]


@pytest.mark.parametrize("redirect_on", ["POST", "GET"])
async def test_aimlapi_key_never_follows_redirect_to_other_host(
    monkeypatch, redirect_on
):
    forwarded = []

    async def foreign(request):
        forwarded.append((request.method, request.headers.get("Authorization")))
        return web.json_response(_completed([]))

    async with _serve(foreign) as foreign_url:

        async def handler(request):
            if request.method == redirect_on:
                raise web.HTTPTemporaryRedirect(location=f"{foreign_url}/run")
            return web.json_response(
                {"id": "run-1", "status": "queued", "next_poll_hint_ms": 1},
                status=202,
            )

        async with _serve(handler) as url:
            monkeypatch.setattr(aimlapi, "_BASE_URL", url)
            with pytest.raises(RuntimeError, match="unexpected redirect"):
                await _provider().make_query("Private query", 3)

    assert forwarded == []


@pytest.mark.parametrize(
    ("status", "payload", "message"),
    [
        (401, {"error": {"message": "Invalid key"}}, r"\(401\): Invalid key"),
        (
            200,
            {
                "id": "r",
                "status": "failed",
                "is_error": True,
                "error": {"message": "x"},
            },
            "failed: x",
        ),
    ],
)
async def test_aimlapi_search_surfaces_errors(monkeypatch, status, payload, message):
    async def handler(request):
        return web.json_response(payload, status=status)

    async with _serve(handler) as url:
        monkeypatch.setattr(aimlapi, "_BASE_URL", url)
        with pytest.raises(RuntimeError, match=message):
            await _provider().make_query("query", 3)
