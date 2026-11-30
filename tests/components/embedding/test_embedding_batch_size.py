from unittest.mock import patch

import pytest

from private_gpt.components.embedding.factories.openai import OpenAIEmbeddingFactory
from private_gpt.settings.settings import (
    EmbeddingModelConfig,
    Settings,
    unsafe_settings,
)

ENDPOINTS = [
    ("https://api.openai.com/v1", "llama_index.embeddings.openai.OpenAIEmbedding"),
    ("http://localhost:11434/v1", "llama_index.embeddings.openai_like.OpenAILikeEmbedding"),
]


def _sent_kwargs(api_base: str, target: str, batch_size: int | None) -> dict:
    settings = Settings(**unsafe_settings)
    settings.openai.api_base = api_base
    settings.openai.api_key = "test"
    settings.openai.embedding_api_base = None
    config = EmbeddingModelConfig(
        name="model", mode="openai", context_window=512, embedding_batch_size=batch_size
    )
    with patch(target) as embedding:
        OpenAIEmbeddingFactory(settings)._create_embedding(config)
    _, kwargs = embedding.call_args
    return kwargs


@pytest.mark.parametrize(("api_base", "target"), ENDPOINTS)
def test_embedding_batch_size_reaches_the_client(api_base: str, target: str) -> None:
    # Regression test: the factories never passed embedding_batch_size, so
    # texts always went in the client library's batches (100 or 10).
    assert _sent_kwargs(api_base, target, 4)["embed_batch_size"] == 4


@pytest.mark.parametrize(("api_base", "target"), ENDPOINTS)
def test_an_unset_batch_size_keeps_the_client_default(api_base: str, target: str) -> None:
    assert "embed_batch_size" not in _sent_kwargs(api_base, target, None)
