from unittest.mock import AsyncMock

import pytest
from mcp.types import ListToolsResult, Tool

from private_gpt.server.mcp._runtime import PersistentMCPClient


def _page(name: str, next_cursor: str | None) -> ListToolsResult:
    return ListToolsResult(
        tools=[Tool(name=name, inputSchema={"type": "object"})],
        nextCursor=next_cursor,
    )


@pytest.mark.asyncio
async def test_list_tools_follows_next_cursor() -> None:
    session = AsyncMock()
    session.list_tools.side_effect = [_page("first", "page-2"), _page("second", None)]
    client = PersistentMCPClient("https://example.com/mcp")
    client._persistent_session = session

    result = await client.list_tools()

    assert [tool.name for tool in result.tools] == ["first", "second"]
    assert result.next_cursor is None
    assert session.list_tools.await_args.kwargs["params"].cursor == "page-2"


@pytest.mark.asyncio
async def test_list_tools_stops_on_repeated_cursor() -> None:
    session = AsyncMock()
    session.list_tools.side_effect = [_page("first", "same"), _page("second", "same")]
    client = PersistentMCPClient("https://example.com/mcp")
    client._persistent_session = session

    result = await client.list_tools()

    assert [tool.name for tool in result.tools] == ["first", "second"]
    assert session.list_tools.await_count == 2
