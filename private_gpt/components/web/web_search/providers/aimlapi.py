import asyncio
import logging
from typing import Any
from urllib.parse import quote

import aiohttp
from pydantic import BaseModel

from private_gpt.components.web.web_search.models import WebSearchResult
from private_gpt.components.web.web_search.providers.base import BaseWebSearchProvider
from private_gpt.settings.settings import Settings

logger = logging.getLogger(__name__)

# The API key is only ever sent to this origin; redirects are never followed.
_BASE_URL = "https://tools.aimlapi.com/v1/tools"
_SEARCH_TOOL = "web/search"
_MAX_RESULTS = 20  # web/search accepts 1-20 results
_PENDING_STATUSES = {"queued", "running"}
_DEFAULT_POLL_MS = 1000


class AimlapiSearchHit(BaseModel):
    url: str
    title: str | None = None
    snippet: str = ""
    published_at: str | None = None


class AimlapiSearchOutput(BaseModel):
    results: list[AimlapiSearchHit]


class AimlapiSearchProvider(BaseWebSearchProvider):
    """Web search through the AI/ML API Toolbox (`web/search` tool)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings.aimlapi
        self._network = settings.server.network

    async def validate(self) -> None:
        if self._network.offline_mode:
            raise ValueError("AI/ML API web search is unavailable in offline mode")
        if not self._settings.api_key or not self._settings.api_key.strip():
            raise ValueError("AI/ML API key is not configured")

    async def make_query(
        self, query: str, num_links: int, **kwargs: Any
    ) -> list[WebSearchResult]:
        query = query.strip()
        if not query:
            raise ValueError("Search query cannot be empty")
        max_results = max(1, min(_MAX_RESULTS, num_links))

        headers = {
            "Authorization": f"Bearer {(self._settings.api_key or '').strip()}",
            "Accept": "application/json",
            "User-Agent": "PrivateGPT",
        }
        timeout = self._settings.timeout
        try:
            async with (
                asyncio.timeout(timeout),
                aiohttp.ClientSession(
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=timeout),
                    trust_env=self._network.proxy.enabled,
                ) as session,
            ):
                run = await self._request(
                    session,
                    "POST",
                    f"{_BASE_URL}/run",
                    json={
                        "tool": _SEARCH_TOOL,
                        "input": {"query": query, "max_results": max_results},
                        "max_cost_usd": self._settings.max_cost_usd,
                        # Leave room to read the reply before our own deadline.
                        "wait_ms": max(1, timeout - 2) * 1000,
                    },
                )
                while run.get("status") in _PENDING_STATUSES and run.get("id"):
                    delay_ms = run.get("next_poll_hint_ms") or _DEFAULT_POLL_MS
                    await asyncio.sleep(delay_ms / 1000)
                    run_id = quote(str(run["id"]), safe="")
                    run = await self._request(
                        session, "GET", f"{_BASE_URL}/runs/{run_id}"
                    )
        except TimeoutError as exc:
            raise TimeoutError("AI/ML API web search timed out") from exc
        except aiohttp.ClientError as exc:
            raise RuntimeError(f"AI/ML API web search failed: {exc}") from exc

        if run.get("is_error") or run.get("status") != "completed":
            error = run.get("error") or {}
            message = error.get("message") if isinstance(error, dict) else error
            raise RuntimeError(
                f"AI/ML API web search failed: {message or run.get('status')}"
            )

        output = AimlapiSearchOutput.model_validate(run.get("output") or {})
        return [
            WebSearchResult(
                idx=index,
                title=hit.title or hit.url,
                url=hit.url,
                description=hit.snippet,
                age=hit.published_at,
            )
            for index, hit in enumerate(output.results[:max_results], start=1)
        ]

    @staticmethod
    async def _request(
        session: aiohttp.ClientSession, method: str, url: str, **kwargs: Any
    ) -> dict[str, Any]:
        async with session.request(
            method, url, allow_redirects=False, **kwargs
        ) as response:
            if 300 <= response.status < 400:
                raise RuntimeError(
                    f"AI/ML API web search failed: unexpected redirect "
                    f"({response.status})"
                )
            try:
                data = await response.json(content_type=None)
            except ValueError:
                data = None
            if response.status >= 400 or not isinstance(data, dict):
                error = data.get("error") if isinstance(data, dict) else None
                message = error.get("message") if isinstance(error, dict) else None
                raise RuntimeError(
                    f"AI/ML API web search failed ({response.status}): "
                    f"{message or 'unexpected response'}"
                )
            return data

    async def close(self) -> None:
        # Each search owns its HTTP session.
        pass
