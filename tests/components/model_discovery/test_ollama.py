from __future__ import annotations

from typing import Any

import pytest

from private_gpt.components.model_discovery.models import ModelKind, ModelProvider
from private_gpt.components.model_discovery.providers.ollama import OllamaStrategy


class _FakeDiscoveryClient:
    def __init__(self, tags_payload: Any) -> None:
        self._tags_payload = tags_payload

    def get_root_json(self, path: str) -> Any:
        assert path == "/api/tags"
        return self._tags_payload


@pytest.mark.parametrize(
    ("model_name", "family"),
    [
        ("qwen3-embedding:0.6b", "qwen3"),
        ("embeddinggemma:300m", "gemma3"),
        ("granite-embedding:30m", "granite"),
        ("bge-m3:latest", "xlm-roberta"),
    ],
)
def test_ollama_classifies_embedding_models_with_non_bert_families(
    model_name: str,
    family: str,
) -> None:
    client = _FakeDiscoveryClient(
        {
            "models": [
                {
                    "name": model_name,
                    "model": model_name,
                    "details": {
                        "family": family,
                        "families": [family],
                    },
                }
            ]
        }
    )

    result = OllamaStrategy().discover(client, fetch_all_pages=False)  # type: ignore[arg-type]

    assert result is not None
    assert result.provider == ModelProvider.OLLAMA
    assert len(result.models) == 1
    assert result.models[0].model.id == model_name
    assert result.models[0].kind == ModelKind.EMBEDDING


def test_ollama_preserves_llm_and_family_based_classification() -> None:
    client = _FakeDiscoveryClient(
        {
            "models": [
                {
                    "name": "qwen3:8b",
                    "model": "qwen3:8b",
                    "details": {"family": "qwen3", "families": ["qwen3"]},
                },
                {
                    "name": "all-minilm:latest",
                    "model": "all-minilm:latest",
                    "details": {"family": "bert", "families": ["bert"]},
                },
            ]
        }
    )

    result = OllamaStrategy().discover(client, fetch_all_pages=False)  # type: ignore[arg-type]

    assert result is not None
    kinds = {item.model.id: item.kind for item in result.models}
    assert kinds == {
        "qwen3:8b": ModelKind.LLM,
        "all-minilm:latest": ModelKind.EMBEDDING,
    }


def test_ollama_respects_force_kind() -> None:
    client = _FakeDiscoveryClient(
        {
            "models": [
                {
                    "name": "qwen3-embedding:0.6b",
                    "model": "qwen3-embedding:0.6b",
                    "details": {"family": "qwen3"},
                }
            ]
        }
    )

    result = OllamaStrategy().discover(
        client,  # type: ignore[arg-type]
        fetch_all_pages=False,
        force_kind=ModelKind.LLM,
    )

    assert result is not None
    assert result.models[0].kind == ModelKind.LLM
