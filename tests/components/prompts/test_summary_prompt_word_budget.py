"""The summary prompt renders the word budget it is given.

`base.j2` says "Make length less than {{ max_words }} words"; without the
budget the prompt read "Make length less than  words" (native port BUG-46).
"""

import pytest

from private_gpt.components.prompts.prompt_builder import PromptBuilderService
from private_gpt.di import get_global_injector


@pytest.fixture
def prompt_builder() -> PromptBuilderService:
    return get_global_injector().get(PromptBuilderService)


def test_summary_prompt_renders_the_word_budget(
    prompt_builder: PromptBuilderService,
) -> None:
    prompt = prompt_builder.create_summary_prompt(max_words=3072)
    formatted = prompt.format()

    assert "Make length less than 3072 words" in formatted
