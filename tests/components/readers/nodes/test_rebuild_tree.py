"""Rebuilding a retrieval excerpt with its root keeps every loaded node."""

from private_gpt.components.readers.nodes.document_node import DocumentRootNode
from private_gpt.components.readers.nodes.section_node import SectionNode
from private_gpt.components.readers.nodes.text_node import TextNode
from private_gpt.components.readers.nodes.tree_node import TreeNode


def test_rebuild_tree_keeps_every_loaded_node() -> None:
    # A retrieval excerpt loads some nodes of a document and rebuilds them with
    # the full root: a missing parent becomes a placeholder (PartialNode).
    # Every loaded node must end up in one of the returned trees, in order.
    root = DocumentRootNode()
    sections: list[TreeNode] = []
    texts: list[TreeNode] = []
    for number in range(4):
        section = SectionNode(text=f"# Section {number}")
        root.add_child(section)
        text = TextNode(text=f"Text {number}")
        section.add_child(text)
        sections.append(section)
        texts.append(text)
    root.update_references()

    def load(nodes: list[TreeNode]) -> list[TreeNode]:
        loaded = [
            node.__class__.from_dict(
                node.dict(include_parent=False, include_children=False)
            )
            for node in nodes
        ]
        return sorted(loaded, key=lambda node: node.abs_idx)

    def flat_ids(roots: list[TreeNode]) -> list[str]:
        return [node.id_ for tree in roots for node in tree.flatten()]

    # Case 1. Section 0 is missing and so is the root, the parent of the loaded
    # sections 1 and 2: section 0's placeholder goes under the root's one.
    loaded = load([texts[0], sections[1], texts[1], sections[2], texts[2]])
    roots = TreeNode.rebuild_tree(loaded, root_node=root)
    assert flat_ids(roots) == [
        root.id_,
        sections[0].id_,
        texts[0].id_,
        sections[1].id_,
        texts[1].id_,
        sections[2].id_,
        texts[2].id_,
    ]

    # Case 2. Only texts are loaded: their sections' placeholders share the
    # root as a missing parent, and each one is a tree of its own.
    loaded = load(texts)
    roots = TreeNode.rebuild_tree(loaded, root_node=root)
    assert flat_ids(roots) == [
        node.id_ for pair in zip(sections, texts, strict=True) for node in pair
    ]
