import json
import logging

import pytest

from private_gpt.events.event_serializer import StreamingEventHandler
from private_gpt.events.models import TextBlock


def test_metadata_is_renamed_to_meta() -> None:
    block = TextBlock.model_validate(
        {"type": "text", "text": "hi", "metadata": {"k": "v"}}
    )
    assert block.metadata == {"k": "v"}
    assert block.model_dump()["_meta"] == {"k": "v"}


def test_tool_result_text_mentioning_metadata_does_not_log_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # `content_block` is a non-discriminated union, so pydantic also tries block
    # classes whose fields expect a block with the raw tool-result string.
    event = {
        "type": "content_block_start",
        "index": 1,
        "block_id": "b1",
        "content_block": {
            "type": "tool_result",
            "tool_use_id": "t1",
            "content": "frontmatter keys: name, description, metadata",
        },
    }
    with caplog.at_level(logging.ERROR):
        parsed = StreamingEventHandler().deserialize(json.dumps(event))
    assert parsed.content_block.content == event["content_block"]["content"]
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
