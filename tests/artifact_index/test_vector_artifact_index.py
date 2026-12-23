from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from llama_index.core.storage.index_store import SimpleIndexStore
from llama_index.core.vector_stores import SimpleVectorStore

from private_gpt.artifact_index import vector_artifact_index
from private_gpt.artifact_index.vector_artifact_index import VectorArtifactIndex
from private_gpt.components.node_store.patched_document_store import (
    PatchedKVDocumentStore,
)


def test_populate_inserts_through_the_patched_document_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: dict[str, Any] = {}

    def load(**kwargs: Any) -> None:
        loaded.update(kwargs)
        raise InterruptedError

    monkeypatch.setattr(vector_artifact_index, "load_index_from_storage", load)
    index = VectorArtifactIndex.__new__(VectorArtifactIndex)
    index.collection, index.artifact, index.embed_model_id = "c", "a", None
    index.vector_store_component = MagicMock()
    index.vector_store_component.vector_store.return_value = SimpleVectorStore()
    index.node_store_component = MagicMock()
    index.node_store_component.index_store.return_value = SimpleIndexStore()
    index.embedding_component = MagicMock()
    index._vector_kwargs = {}

    with pytest.raises(InterruptedError):
        index.populate(Path("unused"))

    assert isinstance(loaded["storage_context"].docstore, PatchedKVDocumentStore)
