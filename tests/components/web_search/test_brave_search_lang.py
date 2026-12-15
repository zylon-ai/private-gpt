"""Brave's Web Search API takes the results' language as ``search_lang``
(an ISO 639-1 code such as ``en``); it documents no ``language`` parameter."""

from unittest.mock import MagicMock

from private_gpt.components.web.web_search.providers.brave import BraveSearchProvider


def _provider() -> BraveSearchProvider:
    settings = MagicMock()
    settings.brave.api_key = "api-key"
    settings.brave.rate_limit = 1.0
    settings.brave.timeout = 30
    return BraveSearchProvider(settings)


def test_language_is_sent_as_search_lang() -> None:
    params = _provider()._build_request_params(
        "rust tokio", 10, 0, "web", True, None, True, "es"
    )

    assert params["search_lang"] == "es"
    assert "language" not in params


def test_no_language_sends_no_search_lang() -> None:
    params = _provider()._build_request_params(
        "rust tokio", 10, 0, "web", True, None, True, None
    )

    assert "search_lang" not in params
