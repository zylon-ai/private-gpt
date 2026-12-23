from typing import Any

import pytest
from llama_index.core.base.llms.types import (
    ChatMessage,
    ImageBlock,
    MessageRole,
    TextBlock,
)
from llama_index.llms.openai.utils import to_openai_message_dicts

from private_gpt.components.llm.custom.openai import PatchedOpenAILLM
from private_gpt.components.llm.custom.openailike import PatchedOpenAILikeLLM
from private_gpt.components.llm.custom.openailikeresponses import (
    PatchedOpenAILikeResponsesLLM,
)
from private_gpt.components.llm.custom.openairesponses import PatchedOpenAIResponsesLLM
from private_gpt.components.llm.llm_helper import max_images_supported, supports_images
from private_gpt.settings.settings import LLMModelConfig

_OPENAI = {"model": "gpt-4o", "api_key": "test"}
_LIKE = {
    "model": "mock",
    "api_key": "test",
    "api_base": "http://localhost:1/v1",
    "context_window": 1234,
    "is_function_calling_model": True,
}


@pytest.mark.parametrize(
    ("llm_class", "kwargs"),
    [
        (PatchedOpenAILLM, _OPENAI),
        (PatchedOpenAIResponsesLLM, _OPENAI),
        (PatchedOpenAILikeLLM, {**_LIKE, "is_chat_model": True}),
        (PatchedOpenAILikeResponsesLLM, _LIKE),
    ],
)
@pytest.mark.parametrize("support_image", [None, 0, 3])
def test_image_support_follows_the_model_config(
    llm_class: type[Any], kwargs: dict[str, Any], support_image: int | None
) -> None:
    config = LLMModelConfig(
        name="mock", mode="openai", type="llm", support_image=support_image
    )
    plain = llm_class(**kwargs).metadata
    llm = llm_class(**kwargs, support_image=support_image)

    assert supports_images(llm, config) is bool(support_image)
    assert max_images_supported(llm, config) == (support_image or 0)
    assert llm.metadata.model_dump() == {
        **llm.metadata.model_dump(),
        **plain.model_dump(),
    }


def test_an_image_block_reaches_the_openai_request() -> None:
    llm = PatchedOpenAILikeLLM(**_LIKE, is_chat_model=True, support_image=1)
    message = ChatMessage(
        role=MessageRole.USER,
        blocks=[
            TextBlock(text="what is this?"),
            ImageBlock(image=b"aGk=", image_mimetype="image/png"),
        ],
    )

    sent = to_openai_message_dicts(llm._normalize_chat_messages([message]))

    assert [part["type"] for part in sent[0]["content"]] == ["text", "image_url"]
