import uuid
from pathlib import Path
from unittest.mock import patch

import pytest
from llama_index.core import MockEmbedding
from llama_index.core import Settings as LlamaIndexSettings

from private_gpt.artifact_index.base_artifact_index import (
    ArtifactIndexStatus,
    IndexNotReadyException,
)
from private_gpt.components.node_store.node_store_component import NodeStoreComponent
from private_gpt.server.ingest.ingest_service import IngestService
from tests.fixtures.mock_injector import MockInjector


def test_populate_non_existent_vector_index_fails(injector: MockInjector) -> None:
    service: IngestService = injector.get(IngestService)

    with patch(
        "private_gpt.artifact_index.vector_artifact_index.VectorArtifactIndex.status",
        return_value=ArtifactIndexStatus.NOT_INITIALIZED,
    ):
        with pytest.raises(ValueError) as error:
            service.populate_vector_index(
                collection="test_collection",
                artifact="non_existent_artifact",
                file_data=Path("test"),
            )
        assert error is not None


def test_delete_non_populated_vector_index_fails(injector: MockInjector) -> None:
    service: IngestService = injector.get(IngestService)

    with patch(
        "private_gpt.artifact_index.vector_artifact_index.VectorArtifactIndex.status",
        return_value=ArtifactIndexStatus.NOT_INITIALIZED,
    ):
        with pytest.raises(ValueError) as error:
            service.delete(
                collection="test_collection",
                artifact="non_existent_artifact",
            )
        assert error is not None

    with patch(
        "private_gpt.artifact_index.vector_artifact_index.VectorArtifactIndex.status",
        return_value=ArtifactIndexStatus.INITIALIZED,
    ):
        with pytest.raises(IndexNotReadyException) as error:
            service.delete(
                collection="test_collection",
                artifact="non_existent_artifact",
            )
        assert error is not None


def test_reused_nodes_do_not_take_over_the_source_artifact(
    injector: MockInjector, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(LlamaIndexSettings, "_embed_model", MockEmbedding(384))
    injector.bind_settings({"data": {"enable_reuse_generated_nodes_before": True}})
    service: IngestService = injector.get(IngestService)
    node_store: NodeStoreComponent = injector.get(NodeStoreComponent)

    collection = f"reuse-{uuid.uuid4().hex}"
    file_data = tmp_path / "notes.md"
    file_data.write_text(
        "# Plan\n\nShip the parser.\n\n## Risks\n\nThe cache can go stale.\n",
        encoding="utf-8",
    )

    # Ingest the same file twice, the second time reusing the first one's nodes
    for artifact in ("first", "second"):
        service.initialize_artifact_indices(collection=collection, artifact=artifact)
        service.populate_vector_index(
            collection=collection,
            artifact=artifact,
            file_data=file_data,
            file_metadata={"file_name": "notes.md"},
        )

    first = node_store.filtered_nodes(collection, artifacts=["first"])
    second = node_store.filtered_nodes(collection, artifacts=["second"])
    first_ids = {node.id_ for node in first}
    second_ids = {node.id_ for node in second}

    assert first, "the source artifact lost its nodes"
    assert len(second) == len(first)
    assert not first_ids & second_ids

    # The copy only points at its own nodes
    for node in second:
        references = {node.parent_id, node.root_id} | {
            info.node_id for info in node.relationships.values()
        }
        assert references - {None} <= second_ids

    # Deleting the source keeps the copy
    service.delete(collection, "first")
    assert {doc.artifact for doc in service.get_ingested_files(collection)} == {
        "second"
    }
    assert len(node_store.filtered_nodes(collection, artifacts=["second"])) == len(
        second
    )
