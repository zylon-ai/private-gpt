"""Merging overlapping expansions charges every node once."""

from llama_index.core.schema import NodeWithScore

from private_gpt.components.ingest.metadata_helper import MetadataNode
from private_gpt.components.postprocessor.tree_expansion.tree_expansion_replacement_post_processor import (
    TreeExpansionReplacementPostProcessor,
)
from private_gpt.components.readers.nodes.document_node import DocumentRootNode
from private_gpt.components.readers.nodes.text_node import TextNode


def test_merging_overlapping_expansions_charges_shared_nodes_once() -> None:
    # Two hits of one document, with 12 tokens of budget each, grow into
    # overlapping expansions: {A, B} for 3 + 5 tokens and {B, C} for 5 + 7.
    # The merged expansion holds each node once, so it must charge each node
    # once: the budget the configuration uses (and so its score) must not
    # count the shared node B twice.
    root = DocumentRootNode()
    texts = []
    for tokens in [3, 5, 7, 11, 13]:
        text = TextNode(text="x", metadata={MetadataNode.TOKEN_COUNT.value: tokens})
        root.add_child(text)
        texts.append(text)
    root.update_references()
    a, b, c = texts[:3]

    processor = TreeExpansionReplacementPostProcessor.model_construct(
        node_component=None, collection="test", max_recalculations=0
    )
    processor._root_nodes = {root.id_: root}
    hits = [NodeWithScore(node=a, score=0.5), NodeWithScore(node=c, score=0.5)]
    selection = processor._evaluate_configuration(hits, 2, 24).node_selection

    assert [subtree.node_ids for subtree in selection.subtrees] == [
        {a.id_, b.id_, c.id_},
        set(),
    ]
    assert selection.subtrees[0].token_count == 3 + 5 + 7
    assert selection.used_token_limit == 3 + 5 + 7
