from collections.abc import Sequence
from typing import Any

from llama_index.core.constants import DATA_KEY, TYPE_KEY
from llama_index.core.schema import BaseNode
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.storage.docstore.types import RefDocInfo
from llama_index.core.storage.docstore.utils import doc_to_json, json_to_doc

from private_gpt.components.readers.nodes.utils import (
    dict_to_tree_node,
)


def json_to_doc_tree(doc_dict: dict[str, Any]) -> BaseNode:
    doc_type = doc_dict[TYPE_KEY]
    data_dict = doc_dict[DATA_KEY]

    if "-" not in doc_type:
        return json_to_doc(doc_dict)

    node_type, version = doc_type.split("-")
    return dict_to_tree_node(version, node_type, data_dict)


KVPairs = list[tuple[str, dict[str, Any]]]


class _RefDocs:
    """Node ids and metadata of the source documents touched by one insert."""

    def __init__(self) -> None:
        self._node_ids: dict[str, dict[str, None]] = {}
        self._metadata: dict[str, dict[str, Any]] = {}
        self._keep_metadata: set[str] = set()

    def __contains__(self, ref_doc_id: str) -> bool:
        return ref_doc_id in self._node_ids

    def load(self, ref_doc_id: str, stored: RefDocInfo | None) -> None:
        info = stored or RefDocInfo()
        self._node_ids[ref_doc_id] = dict.fromkeys(info.node_ids)
        self._metadata[ref_doc_id] = dict(info.metadata)
        if info.metadata:
            self._keep_metadata.add(ref_doc_id)

    def add(self, ref_doc_id: str, node: BaseNode) -> None:
        self._node_ids[ref_doc_id][node.node_id] = None
        if ref_doc_id not in self._keep_metadata:
            self._metadata[ref_doc_id].update(node.metadata or {})

    def kv_pairs(self) -> KVPairs:
        return [
            (key, {"node_ids": list(ids), "metadata": self._metadata[key]})
            for key, ids in self._node_ids.items()
        ]


def _already_exists(node: BaseNode) -> str:
    return (
        f"node_id {node.node_id} already exists. Set allow_update to True to overwrite."
    )


def _kv_pairs(
    nodes: Sequence[BaseNode], ref_docs: _RefDocs, store_text: bool
) -> tuple[KVPairs, KVPairs, KVPairs]:
    node_pairs: KVPairs = []
    metadata_pairs: KVPairs = []
    for node in nodes:
        if store_text:
            node_pairs.append((node.node_id, doc_to_json(node)))
        metadata = {"doc_hash": node.hash}
        if node.ref_doc_id:
            metadata["ref_doc_id"] = node.ref_doc_id
            ref_docs.add(node.ref_doc_id, node)
        metadata_pairs.append((node.node_id, metadata))
    return node_pairs, metadata_pairs, ref_docs.kv_pairs()


class PatchedKVDocumentStore(SimpleDocumentStore):
    """Document store that support tree nodes.

    In the original implementation, the document store
    only supports Llama Index documents. This class
    extends the document store to support tree nodes.

    It also reads the node ids of each source document once per insert. The
    original implementation copies the full list for every node, so inserting a
    document in batches gets slower with each batch.

    """

    def _prepare_kv_pairs(
        self, nodes: Sequence[BaseNode], allow_update: bool, store_text: bool
    ) -> tuple[KVPairs, KVPairs, KVPairs]:
        ref_docs = _RefDocs()
        for node in nodes:
            if not allow_update and self.document_exists(node.node_id):
                raise ValueError(_already_exists(node))
            ref_doc_id = node.ref_doc_id
            if ref_doc_id and ref_doc_id not in ref_docs:
                ref_docs.load(ref_doc_id, self.get_ref_doc_info(ref_doc_id))
        return _kv_pairs(nodes, ref_docs, store_text)

    async def _async_prepare_kv_pairs(
        self, nodes: Sequence[BaseNode], allow_update: bool, store_text: bool
    ) -> tuple[KVPairs, KVPairs, KVPairs]:
        ref_docs = _RefDocs()
        for node in nodes:
            if not allow_update and await self.adocument_exists(node.node_id):
                raise ValueError(_already_exists(node))
            ref_doc_id = node.ref_doc_id
            if ref_doc_id and ref_doc_id not in ref_docs:
                ref_docs.load(ref_doc_id, await self.aget_ref_doc_info(ref_doc_id))
        return _kv_pairs(nodes, ref_docs, store_text)

    @property
    def docs(self) -> dict[str, BaseNode]:
        """Get all documents.

        Returns:
            Dict[str, BaseDocument]: documents

        """
        json_dict = self._kvstore.get_all(collection=self._node_collection)
        return {key: json_to_doc_tree(json) for key, json in json_dict.items()}

    def get_document(self, doc_id: str, raise_error: bool = True) -> BaseNode | None:
        """Get a document from the store.

        Args:
            doc_id (str): document id
            raise_error (bool): raise error if doc_id not found

        """
        json = self._kvstore.get(doc_id, collection=self._node_collection)
        if json is None:
            if raise_error:
                raise ValueError(f"doc_id {doc_id} not found.")
            else:
                return None
        return json_to_doc_tree(json)

    async def aget_document(
        self, doc_id: str, raise_error: bool = True
    ) -> BaseNode | None:
        """Get a document from the store.

        Args:
            doc_id (str): document id
            raise_error (bool): raise error if doc_id not found

        """
        json = await self._kvstore.aget(doc_id, collection=self._node_collection)
        if json is None:
            if raise_error:
                raise ValueError(f"doc_id {doc_id} not found.")
            else:
                return None
        return json_to_doc_tree(json)
