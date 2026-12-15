from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from private_gpt.components.web.web_search.providers.brave import (
    BraveSearchProvider,
    QuotaConsumed,
    RateLimitExceeded,
    ServerError,
)
from private_gpt.settings.settings import Settings


@pytest.fixture
def mock_settings_factory():
    """Factory to create Settings with different configurations."""

    def _create_settings(
        enabled: bool = True,
        provider: str = "mock",
        processor: str = "simple_text",
        **kwargs: Any,
    ) -> Settings:
        # Create a minimal Settings object with web_search configuration
        settings = MagicMock(spec=Settings)
        settings.web_search = MagicMock()
        settings.web_search.enabled = enabled
        settings.web_search.provider = provider
        settings.web_search.processor = processor
        settings.brave = MagicMock()
        settings.brave.api_key = "api-key"
        settings.brave.rate_limit = 1.0
        settings.brave.timeout = 30

        # Add any additional kwargs to settings
        for key, value in kwargs.items():
            setattr(settings.web_search, key, value)

        return settings

    return _create_settings


@pytest.fixture
def mock_brave_json_response() -> dict[str, Any]:
    """Mock JSON response from Brave API."""
    return {
        "web": {
            "results": [
                {
                    "title": "Example Domain",
                    "url": "https://example.com",
                    "description": "Example Domain. This domain is for use in illustrative examples.",
                    "age": "2023-01-15T10:30:00Z",
                },
                {
                    "title": "Test Page",
                    "url": "https://test.com/page",
                    "description": "A test page with useful information",
                    "age": "2023-02-20T14:45:00Z",
                },
            ]
        }
    }


@pytest.fixture
def mock_422_response():
    """Mock aiohttp ClientResponse for 422 error."""
    return {
        "error": {
            "code": "SUBSCRIPTION_TOKEN_INVALID",
            "detail": "The provided subscription token is invalid.",
            "meta": {"component": "authentication"},
            "status": 422,
        },
        "type": "ErrorResponse",
    }


class TestBraveProviderErrorHandling:
    """Tests for BraveSearchProvider HTTP error handling."""

    @pytest.mark.asyncio
    async def test_subscription_token_invalid_error(
        self, mock_settings_factory, mock_422_response
    ):
        """HTTP 422 with token error should raise a meaningful ValueError (no retry)."""
        settings = mock_settings_factory(enabled=True, provider="brave")
        provider = BraveSearchProvider(settings)

        # Mock the aiohttp response
        mock_response = MagicMock()
        mock_response.status = 400
        mock_response.json = AsyncMock(return_value=mock_422_response)

        # Mock the context manager for session.get()
        mock_context = MagicMock()
        mock_context.__aenter__ = AsyncMock(return_value=mock_response)
        mock_context.__aexit__ = AsyncMock(return_value=None)

        # Mock the session
        mock_session = MagicMock()
        mock_session.get.return_value = mock_context

        # Patch _ensure_session to return our mock session
        with (
            patch.object(provider, "_ensure_session", return_value=mock_session),
            pytest.raises(ValueError) as exc,
        ):
            await provider._execute_http_request(
                query="test query",
                num_links=10,
                offset=0,
                result_filter="web",
                safesearch=True,
                freshness=None,
                spellcheck=True,
                language=None,
            )

        # Verify error message
        msg = str(exc.value)
        assert "Brave Search API invalid token" in msg
        assert "SUBSCRIPTION_TOKEN_INVALID" in msg

    @pytest.mark.asyncio
    async def test_rate_limit_header_ok(
        self, mock_settings_factory, mock_brave_json_response
    ):
        """Test response [200 OK] with x-ratelimit-remaining > 0 (should work fine)."""
        settings = mock_settings_factory(enabled=True, provider="brave")
        provider = BraveSearchProvider(settings)

        # Mock the response object: status ok and headers with limit remaining
        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.json = AsyncMock(return_value=mock_brave_json_response)
        mock_response.headers = {
            "x-ratelimit-remaining": "1",  # Enough quota
            "Content-Type": "application/json",
        }

        # Mock async context manager for session.get()
        mock_context = MagicMock()
        mock_context.__aenter__ = AsyncMock(return_value=mock_response)
        mock_context.__aexit__ = AsyncMock(return_value=None)

        mock_session = MagicMock()
        mock_session.get.return_value = mock_context

        with patch.object(provider, "_ensure_session", return_value=mock_session):
            result = await provider._execute_http_request(
                query="python asyncio",
                num_links=10,
                offset=0,
                result_filter="web",
                safesearch=True,
                freshness=None,
                spellcheck=True,
                language=None,
            )
            assert isinstance(result, dict)
            assert "web" in result

    @pytest.mark.asyncio
    async def test_rate_limit_header_exceeded(
        self, mock_settings_factory, mock_brave_json_response
    ):
        settings = mock_settings_factory(enabled=True, provider="brave")
        provider = BraveSearchProvider(settings)

        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.json = AsyncMock(return_value=mock_brave_json_response)
        mock_response.headers = {
            "x-ratelimit-remaining": "0",  # No quota left
            "Content-Type": "application/json",
        }

        mock_context = MagicMock()
        mock_context.__aenter__ = AsyncMock(return_value=mock_response)
        mock_context.__aexit__ = AsyncMock(return_value=None)

        mock_session = MagicMock()
        mock_session.get.return_value = mock_context

        with (
            patch.object(provider, "_ensure_session", return_value=mock_session),
            pytest.raises(QuotaConsumed),
        ):
            await provider._execute_http_request(
                query="python asyncio",
                num_links=10,
                offset=0,
                result_filter="web",
                safesearch=True,
                freshness=None,
                spellcheck=True,
                language=None,
            )


def _fake_session(status: int, body: Any) -> MagicMock:
    """A session whose every GET answers ``status`` with ``body``.

    ``body`` is the parsed JSON, or an exception that ``response.json()`` raises
    (a non-JSON body) or that ``session.get()`` raises (a transport error).
    """
    response = MagicMock()
    response.status = status
    response.headers = {}
    if isinstance(body, aiohttp.ContentTypeError):
        response.json = AsyncMock(side_effect=body)
    else:
        response.json = AsyncMock(return_value=body)

    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=response)
    context.__aexit__ = AsyncMock(return_value=None)

    session = MagicMock()
    if isinstance(body, Exception) and not isinstance(body, aiohttp.ContentTypeError):
        session.get.side_effect = body
    else:
        session.get.return_value = context
    return session


def _non_json_body() -> aiohttp.ContentTypeError:
    return aiohttp.ContentTypeError(MagicMock(), (), message="text/html")


_ERROR_BODY = {"error": {"code": "SOME_CODE", "detail": "Some detail"}}


class TestBraveProviderRetry:
    """Only errors that can pass by waiting are retried (3 attempts in total)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status", "body", "raised"),
        [
            pytest.param(429, _ERROR_BODY, RateLimitExceeded, id="429 rate limited"),
            pytest.param(500, _ERROR_BODY, ServerError, id="500 server error"),
            pytest.param(503, _ERROR_BODY, ServerError, id="503 unavailable"),
            pytest.param(502, _non_json_body(), ServerError, id="502 non-JSON body"),
            pytest.param(
                200,
                aiohttp.ServerDisconnectedError(),
                aiohttp.ServerDisconnectedError,
                id="server disconnected",
            ),
            pytest.param(
                200,
                aiohttp.ClientConnectionError("refused"),
                aiohttp.ClientConnectionError,
                id="connection error",
            ),
            pytest.param(200, TimeoutError(), TimeoutError, id="timeout"),
        ],
    )
    async def test_transient_errors_are_retried(
        self, mock_settings_factory, status, body, raised
    ):
        provider = BraveSearchProvider(mock_settings_factory(provider="brave"))
        session = _fake_session(status, body)

        with (
            patch.object(provider, "_ensure_session", return_value=session),
            patch.object(provider, "_wait_for_rate_limit", AsyncMock()),
            patch("retry_async.api.asyncio.sleep", AsyncMock()),
            pytest.raises(raised),
        ):
            await provider.make_query("python asyncio")

        assert session.get.call_count == 3

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status", "body", "headers", "raised"),
        [
            pytest.param(400, _ERROR_BODY, {}, ValueError, id="400 invalid token"),
            pytest.param(401, _ERROR_BODY, {}, Exception, id="401 unauthorized"),
            pytest.param(404, _ERROR_BODY, {}, Exception, id="404 not found"),
            pytest.param(422, _ERROR_BODY, {}, Exception, id="422 invalid request"),
            pytest.param(400, _non_json_body(), {}, ValueError, id="400 non-JSON body"),
            pytest.param(
                200,
                {"web": {"results": []}},
                {"x-ratelimit-remaining": "0"},
                QuotaConsumed,
                id="quota consumed",
            ),
        ],
    )
    async def test_permanent_errors_are_not_retried(
        self, mock_settings_factory, status, body, headers, raised
    ):
        provider = BraveSearchProvider(mock_settings_factory(provider="brave"))
        session = _fake_session(status, body)
        session.get.return_value.__aenter__.return_value.headers = headers

        with (
            patch.object(provider, "_ensure_session", return_value=session),
            patch.object(provider, "_wait_for_rate_limit", AsyncMock()),
            patch("retry_async.api.asyncio.sleep", AsyncMock()),
            pytest.raises(raised),
        ):
            await provider.make_query("python asyncio")

        assert session.get.call_count == 1
