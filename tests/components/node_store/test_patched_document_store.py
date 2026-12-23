import asyncio
from collections.abc import Sequence
from typing import Any

import pytest
from llama_index.core.schema import (
    BaseNode,
    NodeRelationship,
    RelatedNodeInfo,
    TextNode,
)
from llama_index.core.storage.docstore import SimpleDocumentStore

from private_gpt.components.node_store.patched_document_store import (
    PatchedKVDocumentStore,
)


def _node(node_id: str, source: str | None, **metadata: Any) -> TextNode:
    node = TextNode(id_=node_id, text=f"text {node_id}", metadata=metadata)
    if source:
        node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(node_id=source)
    return node


BATCHES: list[Sequence[BaseNode]] = [
    [_node("a", "doc-1", page=1), _node("b", "doc-1", page=2, sheet="x")],
    [_node("c", "doc-1", page=3), _node("d", "doc-2"), _node("e", None)],
    [_node("a", "doc-1", page=9), _node("f", "doc-2", page=4), _node("f", "doc-2")],
]


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("store_text", [False, True])
def test_stores_the_same_as_llama_index(use_async: bool, store_text: bool) -> None:
    stores = [SimpleDocumentStore(), PatchedKVDocumentStore()]
    for store in stores:
        for batch in BATCHES:
            if use_async:
                asyncio.run(store.async_add_documents(batch, store_text=store_text))
            else:
                store.add_documents(batch, store_text=store_text)
    original, patched = (store.to_dict() for store in stores)
    assert patched == original
    assert original["docstore/ref_doc_info"]["doc-1"]["node_ids"] == ["a", "b", "c"]


def test_existing_node_is_rejected_without_allow_update() -> None:
    store = PatchedKVDocumentStore()
    store.add_documents([_node("a", "doc-1")])
    with pytest.raises(ValueError, match="already exists"):
        store.add_documents([_node("a", "doc-1")], allow_update=False)


def test_source_document_is_read_once_per_insert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = PatchedKVDocumentStore()
    reads: list[str] = []
    monkeypatch.setattr(store, "get_ref_doc_info", lambda key: reads.append(key))
    store.add_documents([_node(str(i), "doc-1") for i in range(50)])
    assert reads == ["doc-1"]
