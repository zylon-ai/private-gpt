import logging

import pytest
from httpx import AsyncClient
from llama_index.core.llms.llm import ToolSelection

from tests.fixtures.mock_injector import MockInjector
from tests.server.chat.test_chat_routes import mock_llm

_SCRIPT = (
    "#!/usr/bin/env python3\n"
    '"""Quick validation script for skills"""\n'
    'ALLOWED = {"name", "description", "metadata"}\n'
)


@pytest.mark.anyio
async def test_stream_text_editor_view_mentioning_metadata_does_not_log_error(
    async_test_client: AsyncClient,
    injector: MockInjector,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Viewing a file whose text contains "metadata" used to log
    # "Failed to convert 'metadata' to '_meta'" when /stream rebuilt the
    # text_editor_code_execution_tool_result event from Redis.
    await mock_llm(
        injector,
        deltas=[
            [
                ToolSelection(
                    tool_id="call_create",
                    tool_name="text_editor_code_execution",
                    tool_kwargs={
                        "command": "create",
                        "path": "quick_validate.py",
                        "file_text": _SCRIPT,
                    },
                )
            ],
            [
                ToolSelection(
                    tool_id="call_view",
                    tool_name="text_editor_code_execution",
                    tool_kwargs={"command": "view", "path": "quick_validate.py"},
                )
            ],
            ["done"],
        ],
    )
    body = {
        "messages": [{"role": "user", "content": "validate the skill"}],
        "tools": [
            {
                "name": "code_execution",
                "type": "code_execution_v1",
                "input_schema": {"type": "object", "properties": {}},
            }
        ],
        "system": [{"extensions": ["zylon"]}],
    }

    with caplog.at_level(logging.ERROR):
        created = await async_test_client.post("/v1/messages/async", json=body)
        assert created.status_code == 200, created.text
        message_id = created.json()["message_id"]
        stream = await async_test_client.get(f"/v1/messages/async/{message_id}/stream")

    assert stream.status_code == 200
    assert "text_editor_code_execution_view_result" in stream.text
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
