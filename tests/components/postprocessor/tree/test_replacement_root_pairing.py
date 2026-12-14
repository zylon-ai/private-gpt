"""Each hit is expanded in its own document root, even when another's is missing."""

from llama_index.core.schema import NodeWithScore

from private_gpt.components.ingest.metadata_helper import MetadataNode
from private_gpt.components.postprocessor.tree_expansion.tree_expansion_replacement_post_processor import (
    TreeExpansionReplacementPostProcessor,
)
from private_gpt.components.readers.nodes.document_node import DocumentRootNode
from private_gpt.components.readers.nodes.text_node import TextNode


class _Store:
    """A node store holding only some document roots."""

    def __init__(self, roots: list[DocumentRootNode]) -> None:
        self.roots = {root.id_: root for root in roots}

    def get_sorted_nodes(
        self, collection: str, node_ids: list[str], limit: int
    ) -> list[DocumentRootNode]:
        return [self.roots[id_] for id_ in node_ids if id_ in self.roots]


def _document() -> tuple[DocumentRootNode, TextNode]:
    root = DocumentRootNode()
    text = TextNode(text="x", metadata={MetadataNode.TOKEN_COUNT.value: 3})
    root.add_child(text)
    root.update_references()
    return root, text


def test_a_missing_root_affects_only_its_own_hit() -> None:
    # Three hits in three documents; the second document's root can't be
    # read. The first and third hits must still be expanded in their own
    # roots, and only the second grows nothing.
    first_root, first = _document()
    missing_root, second = _document()
    third_root, third = _document()
    assert second.root_id == missing_root.id_

    processor = TreeExpansionReplacementPostProcessor.model_construct(
        node_component=_Store([first_root, third_root]),
        collection="test",
        max_recalculations=0,
    )
    hits = [
        NodeWithScore(node=first, score=0.9),
        NodeWithScore(node=second, score=0.8),
        NodeWithScore(node=third, score=0.7),
    ]
    selection = processor._evaluate_configuration(hits, 3, 100).node_selection

    assert selection.root_nodes == [first_root, None, third_root]
    assert [subtree.node_ids for subtree in selection.subtrees] == [
        {first_root.id_, first.id_},
        set(),
        {third_root.id_, third.id_},
    ]
