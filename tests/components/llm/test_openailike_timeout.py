from types import SimpleNamespace
from typing import Any

import pytest

from private_gpt.components.llm.factories.completions.openailike import (
    OpenAILikeCompletionsFactory,
)
from private_gpt.components.llm.factories.responses.openailike import (
    OpenAILikeResponsesFactory,
)
from private_gpt.settings.settings import LLMModelConfig

FACTORIES: list[Any] = [OpenAILikeCompletionsFactory, OpenAILikeResponsesFactory]


def _timeout(factory_cls: Any, request_timeout: float | None) -> float:
    settings = SimpleNamespace(
        openai=SimpleNamespace(
            api_base="http://localhost:1/v1",
            api_key="test",
            request_timeout=request_timeout,
        )
    )
    llm, _ = factory_cls(settings)._create_llm(
        LLMModelConfig(name="model", mode="openai")
    )
    return float(llm.timeout)


@pytest.mark.parametrize("factory_cls", FACTORIES)
def test_request_timeout_reaches_both_compatible_protocols(factory_cls: Any) -> None:
    # Regression test: compatible Chat Completions hard-coded 120 s and
    # ignored openai.request_timeout, which only Responses read.
    assert _timeout(factory_cls, 300.0) == 300.0


@pytest.mark.parametrize("factory_cls", FACTORIES)
def test_an_unset_request_timeout_is_120_seconds(factory_cls: Any) -> None:
    assert _timeout(factory_cls, None) == 120.0
