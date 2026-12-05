import asyncio
import sys
import types
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest

from private_gpt.components.web.web_search.providers import webrouter
from private_gpt.settings.settings import (
    NetworkSettings,
    Settings,
    WebRouterSearchSettings,
)


class FakeWebRouterError(Exception):
    pass


class FakeRouter:
    instances: ClassVar[list["FakeRouter"]] = []
    hits: ClassVar[list[Any]] = []
    error: ClassVar[Exception | None] = None

    def __init__(self, provider: str, **kwargs: Any) -> None:
        self.provider = provider
        self.kwargs = kwargs
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.closed = False
        FakeRouter.instances.append(self)

    async def search(self, query: str, **kwargs: Any) -> Any:
        self.calls.append((query, kwargs))
        if FakeRouter.error is not None:
            raise FakeRouter.error
        return types.SimpleNamespace(results=FakeRouter.hits)

    async def aclose(self) -> None:
        self.closed = True


def _hit(url: str, **kwargs: Any) -> Any:
    fields = {"title": None, "description": None, "content": None}
    fields["published_date"] = None
    fields.update(kwargs)
    return types.SimpleNamespace(url=url, **fields)


@pytest.fixture(autouse=True)
def fake_web_router(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("web_router")
    module.AsyncWebRouter = FakeRouter  # type: ignore[attr-defined]
    module.WebRouterError = FakeWebRouterError  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "web_router", module)
    FakeRouter.instances = []
    FakeRouter.hits = []
    FakeRouter.error = None


def _provider(
    offline: bool = False, **kwargs: Any
) -> webrouter.WebRouterSearchProvider:
    settings = MagicMock(spec=Settings)
    settings.webrouter = WebRouterSearchSettings(**kwargs)
    settings.server = MagicMock()
    settings.server.network = NetworkSettings(offline_mode=offline)
    return webrouter.WebRouterSearchProvider(settings)


async def test_webrouter_validation_respects_offline_mode():
    with pytest.raises(ValueError, match="unavailable in offline mode"):
        await _provider(offline=True).validate()


async def test_webrouter_validation_reports_missing_extra(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setitem(sys.modules, "web_router", None)

    with pytest.raises(ImportError, match="tool-web-search-webrouter"):
        await _provider().validate()


async def test_webrouter_api_key_requires_a_single_backend():
    with pytest.raises(ValueError, match="single backend"):
        await _provider(api_key="synthetic-key").validate()


async def test_webrouter_keyless_search_ignores_environment():
    FakeRouter.hits = [
        _hit(
            "https://science.nasa.gov/mission/voyager/",
            title="Voyager",
            description="Twin spacecraft",
            published_date="2026-01-02",
        ),
        _hit("https://example.com/page", content="Page text"),
    ]
    provider = _provider(timeout=7)

    results = await provider.make_query("  NASA Voyager  ", 5)

    (router,) = FakeRouter.instances
    assert router.provider == "auto"
    assert router.kwargs == {"use_environment": False, "provider_config": {}}
    assert router.calls == [("NASA Voyager", {"max_results": 5, "timeout": 7})]
    assert [(r.idx, r.title, r.url, r.description, r.age) for r in results] == [
        (
            1,
            "Voyager",
            "https://science.nasa.gov/mission/voyager/",
            "Twin spacecraft",
            "2026-01-02",
        ),
        (2, "https://example.com/page", "https://example.com/page", "Page text", None),
    ]


async def test_webrouter_sends_configured_key_only_to_named_backend():
    provider = _provider(provider="Tavily", api_key=" synthetic-key ")

    await provider.make_query("query", 3)

    (router,) = FakeRouter.instances
    assert router.provider == "Tavily"
    assert router.kwargs == {
        "use_environment": False,
        "provider_config": {"tavily": {"api_key": "synthetic-key"}},
    }


async def test_webrouter_limits_results_and_drops_non_http_urls():
    FakeRouter.hits = [
        _hit("javascript:alert(1)"),
        *[_hit(f"https://example.com/{i}") for i in range(5)],
    ]

    results = await _provider().make_query("query", 2)

    assert [r.url for r in results] == [
        "https://example.com/0",
        "https://example.com/1",
    ]
    assert [r.idx for r in results] == [1, 2]


async def test_webrouter_rejects_empty_query():
    with pytest.raises(ValueError, match="cannot be empty"):
        await _provider().make_query("   ", 5)

    assert FakeRouter.instances == []


async def test_webrouter_wraps_library_errors():
    FakeRouter.error = FakeWebRouterError("all backends failed")

    with pytest.raises(RuntimeError, match="WebRouter web search failed"):
        await _provider().make_query("query", 5)


async def test_webrouter_reuses_one_router_and_closes_it():
    provider = _provider()

    await asyncio.gather(*(provider.make_query("query", 1) for _ in range(3)))
    await provider.close()
    await provider.close()

    (router,) = FakeRouter.instances
    assert len(router.calls) == 3
    assert router.closed
