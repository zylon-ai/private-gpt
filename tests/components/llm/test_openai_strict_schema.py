from typing import Any

from pydantic import BaseModel

from private_gpt.components.llm.custom.base import StructuredOutputsParams
from private_gpt.components.llm.custom.openai import PatchedOpenAILLM
from private_gpt.components.llm.custom.strict_schema import to_openai_schema


class Relevance(BaseModel):
    relevant: bool


class Item(BaseModel):
    name: str
    tags: list[str]


class Nested(BaseModel):
    items: list[Item]
    note: str | None


class WithOptional(BaseModel):
    name: str
    note: str | None = None


class FreeForm(BaseModel):
    values: dict[str, Any]


def test_a_plain_model_is_strict_and_forbids_additional_properties() -> None:
    """OpenAI answers 400 to a strict schema without additionalProperties:
    false; web search lost every page to it (relevance check)."""
    response_format = PatchedOpenAILLM._build_openai_response_format(
        StructuredOutputsParams(json_schema=Relevance.model_json_schema())
    )

    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["schema"]["additionalProperties"] is False


def test_nested_objects_are_closed_too() -> None:
    original = Nested.model_json_schema()
    schema, strict = to_openai_schema(original)

    assert strict
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["Item"]["additionalProperties"] is False
    assert "additionalProperties" not in original


def test_what_strict_mode_cannot_express_is_sent_untouched_as_non_strict() -> None:
    for model in (WithOptional, FreeForm):
        original = model.model_json_schema()
        assert to_openai_schema(original) == (original, False)
