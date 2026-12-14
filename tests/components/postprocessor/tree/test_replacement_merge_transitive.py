"""Merging overlapping expansions leaves no node in two expansions."""

from private_gpt.components.ingest.metadata_helper import MetadataNode
from private_gpt.components.postprocessor.tree_expansion.tree_expansion_replacement_post_processor import (
    ExpansionResult,
    TreeExpansionReplacementPostProcessor,
)
from private_gpt.components.readers.nodes.document_node import DocumentRootNode
from private_gpt.components.readers.nodes.text_node import TextNode


def test_an_expansion_grown_by_a_merge_absorbs_one_it_now_overlaps() -> None:
    # Four expansions of one document: {B}, {E}, {A, E} and {A, B}. The first
    # absorbs the last ({A, B}); it now shares A with the third, which it had
    # already compared while disjoint. Merging must go on until no two
    # expansions share a node, else A is picked (and charged) for two hits.
    # Every expansion sharing a node with another, directly or through a
    # third, ends in the first of them, charging each node once.
    root = DocumentRootNode()
    texts = []
    for tokens in [3, 5, 7, 11, 13]:
        text = TextNode(text="x", metadata={MetadataNode.TOKEN_COUNT.value: tokens})
        root.add_child(text)
        texts.append(text)
    root.update_references()
    a, b, _, _, e = (text.id_ for text in texts)

    processor = TreeExpansionReplacementPostProcessor.model_construct(
        node_component=None, collection="test"
    )
    expansions = [
        ExpansionResult(node_ids={b}, token_count=5),
        ExpansionResult(node_ids={e}, token_count=13),
        ExpansionResult(node_ids={a, e}, token_count=3 + 13),
        ExpansionResult(node_ids={a, b}, token_count=3 + 5),
    ]
    merged = processor._merge_subtrees(expansions, [root] * 4)

    assert [result.node_ids for result in merged] == [{a, b, e}, set(), set(), set()]
    assert [result.token_count for result in merged] == [3 + 5 + 13, 0, 0, 0]
