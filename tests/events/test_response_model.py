from collections.abc import AsyncGenerator
from unittest.mock import MagicMock

import pytest

from private_gpt.components.llm.llm_component import LLMComponent
from private_gpt.events.event_folding import fold
from private_gpt.events.models import Event, RawMessageStartEvent, Usage
from private_gpt.events.utils import to_message


async def _events(*events: Event) -> AsyncGenerator[Event, None]:
    for event in events:
        yield event


def test_unit_message_start_reports_the_model() -> None:
    assert RawMessageStartEvent.from_defaults().message.model == "private-gpt"
    assert RawMessageStartEvent.from_defaults(model="qwen3").message.model == "qwen3"


@pytest.mark.asyncio
async def test_unit_non_streaming_response_keeps_the_model() -> None:
    response = await fold(_events(RawMessageStartEvent.from_defaults(model="qwen3")))
    message = to_message(content=response.content, model=response.model)

    assert response.model == "qwen3"
    assert message.model == "qwen3"
    assert to_message(content=[], usage=Usage()).model == "private-gpt"


def test_unit_model_name_resolves_the_default_model() -> None:
    component = MagicMock(spec=LLMComponent)
    component.get_config.return_value.name = "qwen3"
    assert LLMComponent.get_model_name(component) == "qwen3"
    component.get_config.assert_called_once_with(None)

    component.get_config.side_effect = ValueError("unknown model")
    assert LLMComponent.get_model_name(component, "missing") is None
