"""A deleted public message ID must not reuse a completed execution."""

import json

import pytest
from httpx import AsyncClient


@pytest.mark.anyio
async def test_reusing_deleted_id_starts_a_new_execution(
    async_test_client: AsyncClient,
) -> None:
    path = "/v1/messages/async"
    handle = "reusable-message"
    response_ids = []
    for _ in range(2):
        start = await async_test_client.post(
            path,
            params={"message_id": handle},
            json={"messages": [{"role": "user", "content": "Hello"}]},
        )
        assert start.status_code == 200
        assert start.json()["message_id"] == handle
        stream = await async_test_client.get(f"{path}/{handle}/stream")
        assert stream.status_code == 200
        events = [
            json.loads(line.removeprefix("data: "))
            for line in stream.text.splitlines()
            if line.startswith("data: ")
        ]
        assert events, "the replacement execution closed without producing events"
        assert events[0]["type"] == "message_start"
        assert events[-1]["type"] == "message_stop"
        response_ids.append(events[0]["message"]["id"])
        status = await async_test_client.get(f"{path}/{handle}/status")
        assert status.status_code == 200
        assert status.json()["message_id"] == handle
        assert "_execution_id" not in status.json()["metadata"]
        deleted = await async_test_client.delete(f"{path}/{handle}/delete")
        assert deleted.status_code == 200
    assert response_ids[0] != response_ids[1]


@pytest.mark.anyio
async def test_cancel_targets_the_execution_not_the_reusable_handle() -> None:
    from unittest.mock import AsyncMock, MagicMock

    from private_gpt.components.streaming.providers.in_memory_stream_service import (
        InMemoryStreamService,
    )
    from private_gpt.components.streaming.stream.stream_processor import StreamProcessor

    streams = InMemoryStreamService()
    tasks = MagicMock()
    tasks.cancel = AsyncMock(return_value=True)
    processor = StreamProcessor(MagicMock(stream=streams), tasks)
    await streams.create_stream(
        "chat_completion", "public", {"_execution_id": "generation-one"}
    )
    assert await processor.cancel_stream_processing("public")
    tasks.cancel.assert_awaited_once_with("public", execution_id="generation-one")
    assert not await processor.cancel_stream_processing("public")
    assert tasks.cancel.await_count == 1
