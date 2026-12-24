import logging
from typing import Any

import aiohttp

from private_gpt.components.web.web_search.models import WebSearchResult
from private_gpt.components.web.web_search.providers.base import BaseWebSearchProvider
from private_gpt.settings.settings import Settings

logger = logging.getLogger(__name__)

_SERPAPI_URL = "https://serpapi.com/search.json"
_PAGE_SIZE = 10
_MAX_LINKS = 20


class SerpApiSearchProvider(BaseWebSearchProvider):
    def __init__(self, settings: Settings) -> None:
        self._settings = settings.serpapi
        self._network = settings.server.network

    async def validate(self) -> None:
        if self._network.offline_mode:
            raise ValueError("SerpApi web search is unavailable in offline mode")
        if not self._settings.api_key or not self._settings.api_key.strip():
            raise ValueError("SerpApi API key is not configured")

    async def make_query(
        self, query: str, num_links: int, **kwargs: Any
    ) -> list[WebSearchResult]:
        query = query.strip()
        if not query:
            raise ValueError("Search query cannot be empty")

        num_links = max(0, min(_MAX_LINKS, num_links))
        # Keyed by link, because a page boundary can shift between requests and
        # repeat a link. The first, highest-ranked hit is kept.
        hits: dict[str, dict[str, Any]] = {}
        async with aiohttp.ClientSession(
            trust_env=self._network.proxy.enabled,
            timeout=aiohttp.ClientTimeout(total=self._settings.timeout),
        ) as session:
            # Every page is a separate search, so never request more pages than
            # num_links needs, even when Google returns fewer than 10 results.
            for start in range(0, num_links, _PAGE_SIZE):
                data = await self._fetch_page(session, query, start)
                for hit in data.get("organic_results", []):
                    if hit.get("link"):
                        hits.setdefault(hit["link"], hit)
                if not data.get("serpapi_pagination", {}).get("next"):
                    break

        return [
            WebSearchResult(
                idx=index,
                title=hit.get("title") or link,
                url=link,
                description=hit.get("snippet") or "",
                age=hit.get("date"),
            )
            for index, (link, hit) in enumerate(list(hits.items())[:num_links], start=1)
        ]

    async def _fetch_page(
        self, session: aiohttp.ClientSession, query: str, start: int
    ) -> dict[str, Any]:
        api_key = (self._settings.api_key or "").strip()
        params = {
            "engine": "google_light",
            "q": query,
            "source": "private-gpt",
            "api_key": api_key,
        }
        if start:
            params["start"] = str(start)

        data: dict[str, Any] = {}
        # The API key is in the URL, and aiohttp errors can include the URL. The
        # replacement is raised after the handler, so it does not keep the
        # original error as `__context__`.
        failure: Exception | None = None
        try:
            async with session.get(
                _SERPAPI_URL,
                params=params,
                headers={"User-Agent": "PrivateGPT"},
                allow_redirects=False,
            ) as response:
                status = response.status
                body = await response.json(content_type=None)
                data = body if isinstance(body, dict) else {}
        except TimeoutError:
            failure = TimeoutError("SerpApi web search timed out")
        except aiohttp.ClientError as exc:
            failure = RuntimeError(f"SerpApi web search failed: {type(exc).__name__}")
        except ValueError:
            pass  # Not JSON: the checks below raise for the empty data.
        if failure:
            raise failure

        if status == 401:
            raise ValueError("SerpApi rejected the API key (HTTP 401)")
        if status == 429:
            raise RuntimeError("SerpApi search limit reached (HTTP 429)")
        # A search without results is still a "Success", with the reason in `error`.
        if status != 200 or data.get("search_metadata", {}).get("status") != "Success":
            raise RuntimeError(f"SerpApi web search failed (HTTP {status})")
        if "error" in data:
            logger.debug("SerpApi returned no results (HTTP %s)", status)
        return data

    async def close(self) -> None:
        # Each search owns its HTTP session.
        pass
