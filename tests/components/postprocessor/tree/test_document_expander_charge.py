"""A walk charges exactly the nodes it picks, each once."""

from private_gpt.components.ingest.metadata_helper import MetadataNode
from private_gpt.components.postprocessor.tree_expansion.document_expander import (
    DocumentTreeExpander,
)
from private_gpt.components.readers.nodes.document_node import DocumentRootNode
from private_gpt.components.readers.nodes.section_node import SectionNode
from private_gpt.components.readers.nodes.text_node import TextNode


def _text(tokens: int) -> TextNode:
    return TextNode(text="x", metadata={MetadataNode.TOKEN_COUNT.value: tokens})


def _section(tokens: int) -> SectionNode:
    return SectionNode(text="x", metadata={MetadataNode.TOKEN_COUNT.value: tokens})


def test_a_node_dropped_on_a_reverse_stop_gives_its_charge_back() -> None:
    # root: [E (2), A (1) -> [B (5)], C (1, the hit), D (1)], budget 4.
    # C (1) grows sideways: first D (1), then A on its left (1). A's
    # paragraph B (5) does not fit, so A, grown leftwards without all its
    # children, is dropped. Its charge must come back: with it, E (2) still
    # fits, and the walk charges exactly what it picks.
    root = DocumentRootNode()
    e, a, c, d = _text(2), _section(1), _text(1), _text(1)
    b = _text(5)
    for child in [e, a, c, d]:
        root.add_child(child)
    a.add_child(b)
    root.update_references()

    node_ids, token_count = DocumentTreeExpander(c, 4).fill_window()

    assert node_ids == {e.id_, c.id_, d.id_}
    assert token_count == 2 + 1 + 1
