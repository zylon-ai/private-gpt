import asyncio
from typing import TYPE_CHECKING, Any

from private_gpt.components.web.web_search.models import WebSearchResult
from private_gpt.components.web.web_search.providers.base import BaseWebSearchProvider
from private_gpt.settings.settings import Settings
from private_gpt.utils.dependencies import format_missing_dependency_message

if TYPE_CHECKING:
    from web_router import AsyncWebRouter

_EXTRA = "tool-web-search-webrouter"


class WebRouterSearchProvider(BaseWebSearchProvider):
    """Web search through WebRouter.

    With no API key, WebRouter serves search from its keyless backends.
    Provider keys in the process environment are ignored; only the key set in
    ``webrouter.api_key`` is sent, to the backend named in ``webrouter.provider``.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings.webrouter
        self._network = settings.server.network
        self._router: AsyncWebRouter | None = None
        self._router_lock = asyncio.Lock()

    async def validate(self) -> None:
        if self._network.offline_mode:
            raise ValueError("WebRouter web search is unavailable in offline mode")

        try:
            import web_router  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                format_missing_dependency_message("WebRouter web search", extras=_EXTRA)
            ) from exc

        self._provider_config()

    async def make_query(
        self, query: str, num_links: int, **kwargs: Any
    ) -> list[WebSearchResult]:
        from web_router import WebRouterError

        query = query.strip()
        if not query:
            raise ValueError("Search query cannot be empty")

        router = await self._get_router()
        try:
            response = await router.search(
                query,
                max_results=max(1, num_links),
                timeout=self._settings.timeout,
            )
        except WebRouterError as exc:
            raise RuntimeError(f"WebRouter web search failed: {exc}") from exc

        results = [
            hit
            for hit in response.results
            if hit.url.startswith(("https://", "http://"))
        ]
        return [
            WebSearchResult(
                idx=index,
                title=hit.title or hit.url,
                url=hit.url,
                description=hit.description or hit.content or "",
                age=hit.published_date,
            )
            for index, hit in enumerate(results[: max(0, num_links)], start=1)
        ]

    async def close(self) -> None:
        async with self._router_lock:
            router, self._router = self._router, None
        if router is not None:
            await router.aclose()

    async def _get_router(self) -> "AsyncWebRouter":
        async with self._router_lock:
            if self._router is None:
                # Building the backends sets up HTTP clients, which blocks.
                self._router = await asyncio.to_thread(self._build_router)
            return self._router

    def _build_router(self) -> "AsyncWebRouter":
        from web_router import AsyncWebRouter

        return AsyncWebRouter(
            self._settings.provider,
            use_environment=False,
            provider_config=self._provider_config(),
        )

    def _provider_config(self) -> dict[str, dict[str, Any]]:
        api_key = (self._settings.api_key or "").strip()
        if not api_key:
            return {}
        backend = self._settings.provider.strip().casefold()
        if backend in {"", "auto", "max"} or ":" in backend:
            raise ValueError(
                "Set webrouter.provider to a single backend name to use "
                "webrouter.api_key"
            )
        return {backend: {"api_key": api_key}}
