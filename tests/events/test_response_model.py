from collections.abc import AsyncGenerator
from unittest.mock import MagicMock

import pytest

from private_gpt.components.llm.llm_component import LLMComponent
from private_gpt.components.llm.registry import LLMInstance, LLMRegistry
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


def _component(default_model_id: str | None) -> MagicMock:
    registry = LLMRegistry()
    qwen = LLMInstance.model_construct(llm=MagicMock())
    registry.register("qwen3", qwen, aliases=["Qwen/Qwen3-32B", LLMRegistry.default()])
    registry.register("llama", LLMInstance.model_construct(llm=MagicMock()))
    component = MagicMock(spec=LLMComponent)
    component.registry = registry
    component.llm_models = {"qwen3": MagicMock(), "llama": MagicMock()}
    component._default_model_id = default_model_id
    return component


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        (None, "qwen3"),
        ("default", "qwen3"),
        ("Qwen/Qwen3-32B", "qwen3"),
        ("qwen3", "qwen3"),
        ("llama", "llama"),
        ("missing", None),
    ],
)
def test_unit_model_name_resolves_names_and_aliases(
    model_id: str | None, expected: str | None
) -> None:
    component = _component(default_model_id="qwen3")
    assert LLMComponent.get_model_name(component, model_id) == expected


def test_unit_model_name_without_models() -> None:
    assert LLMComponent.get_model_name(_component(default_model_id=None)) is None
