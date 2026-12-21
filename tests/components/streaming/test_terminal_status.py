"""An API cancelling on another replica can race the owning relay's EOF."""

import os
from uuid import uuid4

import pytest
from redis.asyncio import Redis

from private_gpt.components.streaming.providers.in_memory_stream_service import (
    InMemoryStreamService,
)
from private_gpt.components.streaming.providers.models import StreamStatus
from private_gpt.components.streaming.providers.redis_stream_service import (
    RedisStreamConfig,
    RedisStreamService,
)


@pytest.mark.anyio
@pytest.mark.parametrize("backend", ["memory", "redis"])
@pytest.mark.parametrize("winner", [StreamStatus.CANCELLED, StreamStatus.COMPLETED])
async def test_first_terminal_status_wins(backend: str, winner: StreamStatus) -> None:
    client = None
    if backend == "redis":
        url = os.getenv("PGPT_TEST_STREAM_REDIS_URL")
        if not url:
            pytest.skip("set PGPT_TEST_STREAM_REDIS_URL to an isolated test Redis")
        config = RedisStreamConfig(
            redis_url=url,
            stream_prefix="test-stream",
            status_prefix="test-status",
            expiry_seconds=60,
            max_stream_length=100,
            minimum_connections=None,
        )
        client = Redis.from_url(url, decode_responses=True)
        service = RedisStreamService(config, client)
    else:
        service = InMemoryStreamService()
    handle = await service.create_stream("chat_completion", str(uuid4()))
    try:
        await service.update_stream_status(handle, winner)
        before = await service.get_stream_metadata(handle)
        assert before is not None
        snapshot = before.model_dump()
        for late in (
            StreamStatus.COMPLETED,
            StreamStatus.CANCELLED,
            StreamStatus.PROCESSING,
        ):
            await service.update_stream_status(handle, late)
            after = await service.get_stream_metadata(handle)
            assert after is not None
            assert after.model_dump() == snapshot
    finally:
        await service.clean_up_stream(handle)
        await service.close()
        if client is not None:
            await client.aclose()
