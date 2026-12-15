"""OpenAI and OpenAI-compatible embeddings send texts with their line breaks."""

import asyncio
import json

import httpx
import pytest

from private_gpt.components.embedding.factories.openai import OpenAIEmbeddingFactory
from private_gpt.settings.settings import (
    EmbeddingModelConfig,
    Settings,
    unsafe_settings,
)

ENDPOINTS = ["https://api.openai.com/v1", "http://localhost:11434/v1"]


def _answer(request: httpx.Request) -> httpx.Response:
    texts = json.loads(request.content)["input"]
    return httpx.Response(
        200,
        json={
            "object": "list",
            "model": "model",
            "data": [
                {"object": "embedding", "index": at, "embedding": [0.5]}
                for at in range(len(texts))
            ],
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        },
    )


@pytest.mark.parametrize("api_base", ENDPOINTS)
def test_documents_and_queries_are_embedded_with_their_line_breaks(
    api_base: str,
) -> None:
    # llama-index's OpenAI client replaced every "\n" with a space before
    # sending a text: documents and queries were embedded without their line
    # breaks (BUG-35). Every path sends the text as it is.
    settings = Settings(**unsafe_settings)
    settings.openai.api_base = api_base
    settings.openai.api_key = "test"
    settings.openai.embedding_api_base = None
    config = EmbeddingModelConfig(
        name="text-embedding-3-small", mode="openai", context_window=512
    )
    embedding, _ = OpenAIEmbeddingFactory(settings)._create_embedding(config)

    sent: list[list[str]] = []

    def record(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["input"])
        return _answer(request)

    async def arecord(request: httpx.Request) -> httpx.Response:
        return record(request)

    embedding._http_client = httpx.Client(transport=httpx.MockTransport(record))
    embedding._async_http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(arecord)
    )

    embedding.get_query_embedding("a\nquery")
    embedding.get_text_embedding("a\ndocument")
    embedding.get_text_embedding_batch(["one\nrow", "two\n\nrows"])

    async def run_async() -> None:
        await embedding.aget_query_embedding("an\nasync query")
        await embedding.aget_text_embedding("an\nasync document")
        await embedding.aget_text_embedding_batch(["three\nrow", "four\nrow"])

    asyncio.run(run_async())

    assert sent == [
        ["a\nquery"],
        ["a\ndocument"],
        ["one\nrow", "two\n\nrows"],
        ["an\nasync query"],
        ["an\nasync document"],
        ["three\nrow", "four\nrow"],
    ]
