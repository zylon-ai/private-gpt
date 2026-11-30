from unittest.mock import AsyncMock, Mock, call

import pytest
from llama_index.core.vector_stores.types import VectorStoreQuery
from llama_index.core.vector_stores.utils import node_to_metadata_dict
from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.http.models import Record, ScoredPoint

from private_gpt.components.readers.nodes.text_node import TextNode
from private_gpt.components.vector_store.patched_qdrant_store import (
    PatchedQdrantVectorStore,
)


class _Executor:
    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def map(self, function: object, batches: list[list[str]]) -> list[None]:
        results = []
        for batch in batches:
            self.batches.append(batch)
            results.append(function(batch))  # type: ignore[operator]
        return results


def test_add_uses_executor_with_fork_free_qdrant_uploads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = PatchedQdrantVectorStore.model_construct()
    client = Mock()
    executor = _Executor()
    monkeypatch.setattr(
        PatchedQdrantVectorStore,
        "executor",
        classmethod(lambda cls, **kwargs: executor),
    )
    object.__setattr__(store, "_collection_initialized", True)
    object.__setattr__(store, "_legacy_vector_format", True)
    object.__setattr__(store, "_client", client)
    object.__setattr__(store, "collection_name", "test")
    object.__setattr__(store, "sparse_vector_name", "sparse")
    object.__setattr__(store, "batch_size", 2)
    object.__setattr__(store, "max_retries", 1)
    object.__setattr__(store, "parallel", 3)
    object.__setattr__(
        store,
        "_build_points",
        Mock(return_value=(["p1", "p2", "p3", "p4", "p5"], ["id"])),
    )

    assert store.add([Mock()]) == ["id"]

    assert executor.batches == [["p1", "p2"], ["p3", "p4"], ["p5"]]
    assert client.upload_points.call_args_list == [
        call(
            collection_name="test",
            points=batch,
            batch_size=2,
            parallel=1,
            max_retries=1,
            wait=True,
            shard_key_selector=None,
        )
        for batch in executor.batches
    ]


async def test_async_add_uses_bounded_batch_consumers() -> None:
    store = PatchedQdrantVectorStore.model_construct()
    async_client = AsyncMock()
    object.__setattr__(store, "_client", Mock(_client=object()))
    object.__setattr__(store, "_aclient", async_client)
    object.__setattr__(store, "_collection_initialized", True)
    object.__setattr__(store, "_legacy_vector_format", True)
    object.__setattr__(store, "collection_name", "test")
    object.__setattr__(store, "sparse_vector_name", "sparse")
    object.__setattr__(store, "batch_size", 2)
    object.__setattr__(store, "max_retries", 1)
    object.__setattr__(store, "parallel", 2)
    object.__setattr__(store, "_ensure_async_client", Mock())
    object.__setattr__(store, "_acollection_exists", AsyncMock(return_value=True))
    object.__setattr__(
        store,
        "_build_points",
        Mock(return_value=(["p1", "p2", "p3", "p4", "p5"], ["id"])),
    )

    assert await store.async_add([Mock()]) == ["id"]

    async_client.upsert.assert_has_awaits(
        [
            call(
                collection_name="test",
                points=["p1", "p2"],
                wait=True,
                shard_key_selector=None,
            ),
            call(
                collection_name="test",
                points=["p3", "p4"],
                wait=True,
                shard_key_selector=None,
            ),
            call(
                collection_name="test",
                points=["p5"],
                wait=True,
                shard_key_selector=None,
            ),
        ],
        any_order=True,
    )


def _text_node_payload() -> tuple[str, dict]:
    node = TextNode(text="Orthogonal to the query.")
    payload = node_to_metadata_dict(node, remove_text=False, flat_metadata=False)
    return node.node_id, payload


def test_process_point_keeps_a_score_of_zero() -> None:
    """A hit scoring exactly 0 (a vector orthogonal to the query, or the zero
    vector of a node with nothing to embed) keeps its score: it is no match,
    and must not be ranked as a perfect one."""
    node_id, payload = _text_node_payload()
    point = ScoredPoint(id=node_id, version=0, score=0.0, payload=payload)

    node, point_id, similarity = PatchedQdrantVectorStore._process_point(point)

    assert (node.node_id, point_id, similarity) == (node_id, node_id, 0.0)


def test_process_point_scores_a_point_without_score_as_one() -> None:
    node_id, payload = _text_node_payload()
    record = Record(id=node_id, payload=payload)

    _, _, similarity = PatchedQdrantVectorStore._process_point(record)

    assert similarity == 1.0


def test_a_node_with_nothing_embedded_is_stored_but_never_found() -> None:
    """A node stored with the zero vector (nothing to embed) is marked: no
    search finds it, with or without a threshold, and a read by id does."""
    store = PatchedQdrantVectorStore(
        client=QdrantClient(location=":memory:"),
        aclient=AsyncQdrantClient(location=":memory:"),
        collection_name="nothing-embedded",
        embed_dim=2,
        parallel=1,
    )
    embedded = TextNode(text="Found.", embedding=[1.0, 0.0])
    orthogonal = TextNode(text="Orthogonal.", embedding=[0.0, 1.0])
    nothing = TextNode(text="", embedding=[0, 0])
    store.add([embedded, orthogonal, nothing])

    for threshold in ({}, {"score_threshold": 0.0}):
        found = store.query(
            VectorStoreQuery(query_embedding=[1.0, 0.0], similarity_top_k=10),
            **threshold,
        )
        assert found.ids == [embedded.node_id, orthogonal.node_id]
    assert found.similarities == [1.0, 0.0]
    read = store.get_nodes(node_ids=[nothing.node_id])
    assert [node.node_id for node in read] == [nothing.node_id]
