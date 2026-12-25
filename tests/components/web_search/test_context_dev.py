import httpx
import pytest
from pytest_httpx import HTTPXMock

from private_gpt.components.web.web_search.web_search_service import WebSearchService
from tests.fixtures.mock_injector import MockInjector

_SEARCH = "https://api.context.dev/v1/search"
_SETTINGS = {
    "web_fetch": {"enabled": False},
    "web_search": {
        "enabled": True,
        "provider": "context_dev",
        "processor": "simple_text",
        "num_links": 2,
    },
    "context_dev": {"api_key": "context-test"},
    "brave": {"api_key": "brave-test"},
    "parallel": {"api_key": "parallel-test"},
}


@pytest.mark.parametrize("async_test_client", [_SETTINGS], indirect=True)
async def test_context_search_tool(
    async_test_client: httpx.AsyncClient, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(
        method="POST",
        url=_SEARCH,
        match_headers={"Authorization": "Bearer context-test"},
        match_json={
            "query": "Voyager",
            "index": {"id": "web", "highlights": {}},
            "limit": 10,
        },
        json={
            "results": [
                {"url": "file:///invalid"},
                {
                    "title": "NASA",
                    "url": "https://example.org/voyager",
                    "description": "Summary",
                    "highlights": ["First passage", "Second passage"],
                },
                {"url": "https://example.org/news", "description": "News"},
                {"url": "https://example.org/extra", "description": "Extra"},
            ]
        },
    )
    response = await async_test_client.post(
        "/v1/tools/web-search", json={"query": "Voyager"}
    )
    assert response.status_code == 200
    assert not response.json()["is_error"]
    assert "First passage" in response.text
    assert "Second passage" in response.text
    assert "https://example.org/voyager" in response.text
    assert "News" in response.text
    assert "Extra" not in response.text
    assert "file:///" not in response.text


@pytest.mark.parametrize("key", ["", " ", "prefix-${UNRESOLVED}"])
async def test_context_rejects_missing_key(
    injector: MockInjector, httpx_mock: HTTPXMock, key: str
) -> None:
    injector.bind_settings({**_SETTINGS, "context_dev": {"api_key": key}})
    with pytest.raises(ValueError, match=r"Context[.]dev API key"):
        await injector.get(WebSearchService).search("Voyager")
    assert not httpx_mock.get_requests()


async def test_context_failure_does_not_expose_credentials(
    injector: MockInjector, httpx_mock: HTTPXMock
) -> None:
    injector.bind_settings(_SETTINGS)
    httpx_mock.add_exception(httpx.ConnectError("context-test"), url=_SEARCH)
    with pytest.raises(RuntimeError, match=r"Context[.]dev") as error:
        await injector.get(WebSearchService).search("Voyager")
    assert "context-test" not in str(error.value)
    assert error.value.__context__ is None
