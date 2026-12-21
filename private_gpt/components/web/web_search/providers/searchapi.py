import logging
from typing import Any

import aiohttp

from private_gpt.components.web.web_search.models import WebSearchResult
from private_gpt.components.web.web_search.providers.base import BaseWebSearchProvider
from private_gpt.settings.settings import Settings

logger = logging.getLogger(__name__)

_SEARCHAPI_URL = "https://www.searchapi.io/api/v1/search"
_MAX_LINKS = 20
# Google returns up to 10 organic results per page, often fewer.
_MAX_PAGES = 3
_NO_RESULTS_ERROR = "Google didn't return any results."


class SearchApiSearchProvider(BaseWebSearchProvider):
    def __init__(self, settings: Settings) -> None:
        self._settings = settings.searchapi
        self._network = settings.server.network

    async def validate(self) -> None:
        if self._network.offline_mode:
            raise ValueError("SearchApi web search is unavailable in offline mode")
        if not self._api_key():
            raise ValueError("SearchApi API key is not configured")

    async def make_query(
        self, query: str, num_links: int, **kwargs: Any
    ) -> list[WebSearchResult]:
        query = query.strip()
        if not query:
            raise ValueError("Search query cannot be empty")

        await self.validate()
        num_links = max(0, min(_MAX_LINKS, num_links))

        hits: list[dict[str, Any]] = []
        seen: set[str] = set()
        async with aiohttp.ClientSession(
            trust_env=self._network.proxy.enabled,
            timeout=aiohttp.ClientTimeout(total=self._settings.timeout),
        ) as session:
            for page in range(1, _MAX_PAGES + 1):
                if len(hits) >= num_links:
                    break
                page_hits, has_next = await self._search_page(session, query, page)
                new_hits = [hit for hit in page_hits if hit["link"] not in seen]
                for hit in new_hits:
                    seen.add(hit["link"])
                    hits.append(hit)
                if not new_hits or not has_next:
                    break

        return [
            WebSearchResult(
                idx=index,
                title=hit.get("title") or hit["link"],
                url=hit["link"],
                description=hit.get("snippet") or "",
                age=hit.get("date"),
            )
            for index, hit in enumerate(hits[:num_links], start=1)
        ]

    async def _search_page(
        self, session: aiohttp.ClientSession, query: str, page: int
    ) -> tuple[list[dict[str, Any]], bool]:
        params = {"engine": "google", "q": query, "page": str(page)}
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self._api_key()}",
            "User-Agent": "PrivateGPT",
        }
        async with session.get(
            _SEARCHAPI_URL, params=params, headers=headers, allow_redirects=False
        ) as response:
            try:
                data = await response.json(content_type=None)
            except ValueError:
                data = None
            status = response.status

        error = data.get("error") if isinstance(data, dict) else None
        if status == 401:
            raise ValueError(f"SearchApi rejected the API key ({error})")
        if status >= 400 or not isinstance(data, dict):
            raise RuntimeError(f"SearchApi web search failed ({status}): {error}")
        if error:
            if error == _NO_RESULTS_ERROR:
                return [], False
            raise RuntimeError(f"SearchApi web search failed: {error}")

        results = data.get("organic_results") or []
        logger.debug(
            "SearchApi returned %d organic results for page %d", len(results), page
        )
        hits = [r for r in results if isinstance(r, dict) and r.get("link")]
        pagination = data.get("pagination")
        has_next = isinstance(pagination, dict) and bool(pagination.get("next"))
        return hits, has_next

    def _api_key(self) -> str:
        return (self._settings.api_key or "").strip()

    async def close(self) -> None:
        # Each search owns its HTTP session.
        pass
