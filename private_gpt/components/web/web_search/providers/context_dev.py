import asyncio
from fnmatch import fnmatchcase
from typing import Any

import httpx
from pydantic import AnyHttpUrl, BaseModel, Field, ValidationError

from private_gpt.components.web.web_search.models import WebSearchResult
from private_gpt.components.web.web_search.providers.base import BaseWebSearchProvider
from private_gpt.settings.settings import Settings

_SEARCH_URL = "https://api.context.dev/v1/search"


class _Hit(BaseModel):
    url: AnyHttpUrl
    title: str = ""
    description: str = ""
    highlights: list[str] = Field(default_factory=list)
    published_at: str | None = None


class ContextDevSearchProvider(BaseWebSearchProvider):
    def __init__(self, settings: Settings) -> None:
        self._settings = settings.context_dev
        self._network = settings.server.network

    def _api_key(self) -> str:
        if self._network.offline_mode:
            raise ValueError("Context.dev web search is unavailable in offline mode")
        key = self._settings.api_key
        value = key.get_secret_value().strip() if key else ""
        if not value or "${" in value or not value.isascii() or not value.isprintable():
            raise ValueError("Configure a valid Context.dev API key")
        return value

    def _proxy(self) -> httpx.Proxy | None:
        proxy = self._network.proxy
        if not proxy.enabled:
            return None
        for pattern in (proxy.bypass or "").lower().split(","):
            if fnmatchcase("api.context.dev", pattern.strip()):
                return None
        url = proxy.https_proxy or proxy.http_proxy
        if url:
            try:
                auth = None
                if proxy.username and proxy.password:
                    auth = (proxy.username, proxy.password)
                return httpx.Proxy(url, auth=auth)
            except (httpx.InvalidURL, ValueError):
                pass
        raise ValueError("Configure a valid proxy for Context.dev search")

    async def validate(self) -> None:
        self._api_key()
        self._proxy()

    async def make_query(
        self, query: str, num_links: int, **kwargs: Any
    ) -> list[WebSearchResult]:
        key = self._api_key()
        query = query.strip()
        if not 1 <= len(query) <= 500:
            raise ValueError("Context.dev search requires 1 to 500 characters")
        if num_links <= 0:
            return []

        payload = {
            "query": query,
            "index": {"id": "web", "highlights": {}},
            "limit": min(100, max(10, num_links)),
        }
        proxy = self._proxy()
        error = "Context.dev search failed"
        try:
            async with (
                asyncio.timeout(self._settings.timeout),
                httpx.AsyncClient(
                    proxy=proxy, trust_env=False, follow_redirects=False
                ) as client,
            ):
                response = await client.post(
                    _SEARCH_URL,
                    headers={"Authorization": f"Bearer {key}"},
                    json=payload,
                    timeout=self._settings.timeout,
                )
            if response.is_success:
                return _parse_results(response.json(), num_links)
            error = f"Context.dev search failed (HTTP {response.status_code})"
        except (TimeoutError, httpx.TimeoutException):
            error = "Context.dev search timed out"
        except (httpx.HTTPError, ValueError):
            pass
        raise RuntimeError(error)

    async def close(self) -> None:
        pass


def _parse_results(data: Any, limit: int) -> list[WebSearchResult]:
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError("Invalid Context.dev search response")
    results: list[WebSearchResult] = []
    for row in data["results"]:
        try:
            hit = _Hit.model_validate(row)
        except ValidationError:
            continue
        if hit.url.username or hit.url.password:
            continue
        passages = "\n\n".join(s.strip() for s in hit.highlights if s.strip())
        results.append(
            WebSearchResult(
                idx=len(results) + 1,
                title=hit.title or str(hit.url),
                url=str(hit.url),
                description=passages or hit.description,
                age=hit.published_at,
            )
        )
        if len(results) == limit:
            break
    if data["results"] and not results:
        raise ValueError("No valid Context.dev search results")
    return results
