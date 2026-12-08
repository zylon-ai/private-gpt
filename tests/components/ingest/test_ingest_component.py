import uuid
from pathlib import Path

import pytest
from llama_index.core import MockEmbedding
from llama_index.core import Settings as LlamaIndexSettings

from private_gpt.artifact_index.base_artifact_index import ArtifactIndexStatus
from private_gpt.components.node_store.node_store_component import NodeStoreComponent
from private_gpt.server.ingest.ingest_service import IngestService
from tests.fixtures.mock_injector import MockInjector


def _stored_texts(
    node_store: NodeStoreComponent, collection: str, artifact: str
) -> list[str]:
    nodes = node_store.filtered_nodes(collection, artifacts=[artifact])
    return sorted(
        text
        for text in (node.get_content(metadata_mode="none") for node in nodes)
        if text
    )


@pytest.mark.parametrize("use_async", [False, True])
def test_failed_reingestion_keeps_the_previous_content(
    injector: MockInjector,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_async: bool,
) -> None:
    monkeypatch.setattr(LlamaIndexSettings, "_embed_model", MockEmbedding(384))
    service: IngestService = injector.get(IngestService)
    node_store: NodeStoreComponent = injector.get(NodeStoreComponent)

    collection = f"reingest-{uuid.uuid4().hex}"
    artifact = "notes"
    file_data = tmp_path / "notes.md"

    def ingest(text: str) -> None:
        file_data.write_text(text, encoding="utf-8")
        service.initialize_artifact_indices(collection=collection, artifact=artifact)
        service.populate_vector_index(
            collection=collection,
            artifact=artifact,
            file_data=file_data,
            file_metadata={"file_name": "notes.md"},
            use_async=use_async,
        )

    ingest("# Plan\n\nThe launch is on Monday.\n")
    before = _stored_texts(node_store, collection, artifact)
    assert any("Monday" in text for text in before)

    # The embedding service goes down while the new version is ingested
    def fail(*args: object, **kwargs: object) -> None:
        raise ConnectionError("embedding service unavailable")

    for method in ("_get_text_embeddings", "_aget_text_embeddings"):
        monkeypatch.setattr(MockEmbedding, method, fail)

    with pytest.raises(ConnectionError):
        ingest("# Plan\n\nThe launch moved to Friday.\n")

    assert _stored_texts(node_store, collection, artifact) == before
    assert (
        service._make_vector_artifact_index(collection, artifact).status()
        == ArtifactIndexStatus.POPULATED
    )
    assert [doc.artifact for doc in service.get_ingested_files(collection)] == [
        artifact
    ]


def test_reingestion_replaces_the_previous_content(
    injector: MockInjector, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(LlamaIndexSettings, "_embed_model", MockEmbedding(384))
    service: IngestService = injector.get(IngestService)
    node_store: NodeStoreComponent = injector.get(NodeStoreComponent)

    collection = f"reingest-{uuid.uuid4().hex}"
    artifact = "notes"
    file_data = tmp_path / "notes.md"

    for text in (
        "# Plan\n\nThe launch is on Monday.\n",
        "# Plan\n\nThe launch moved to Friday.\n",
    ):
        file_data.write_text(text, encoding="utf-8")
        service.initialize_artifact_indices(collection=collection, artifact=artifact)
        service.populate_vector_index(
            collection=collection,
            artifact=artifact,
            file_data=file_data,
            file_metadata={"file_name": "notes.md"},
        )

    texts = _stored_texts(node_store, collection, artifact)
    assert any("Friday" in text for text in texts)
    assert not any("Monday" in text for text in texts)
