"""A table's passage renders no more than its expansion charged.

A table is stored as a table node (no tokens of its own) with a row node per
row; its first row's count holds the table's header, which every passage of
the table prints before its first row. Growth charges rows one by one, the
header with the first row it picks, and stops at the first row that doesn't
fit; the passage prints the header and the picked rows, never the whole
table.
"""

import json
import random

import pandas as pd
from llama_index.core.schema import MetadataMode, NodeWithScore

from private_gpt.components.ingest.transformations.include_token_count_to_nodes_transform import (
    IncludeTokenCountIntoNodesTransform,
)
from private_gpt.components.postprocessor.tree_expansion.document_expander import (
    DocumentTreeExpander,
)
from private_gpt.components.postprocessor.tree_expansion.tree_expansion_replacement_post_processor import (
    TreeExpansionReplacementPostProcessor,
)
from private_gpt.components.readers.nodes.document_node import DocumentRootNode
from private_gpt.components.readers.nodes.section_node import SectionNode
from private_gpt.components.readers.nodes.table_node import TableNode, TableRowNode
from private_gpt.components.readers.nodes.text_node import TextNode
from private_gpt.components.readers.nodes.tree_node import TreeNode


def _words(text: str) -> int:
    return len(text.split())


def _table(rows: list[list[str]], header: list[str]) -> TableNode:
    table = TableNode(df=pd.DataFrame(rows, columns=header), description="a table")
    for row in rows:
        table.add_child(TableRowNode(header=header, content=row))
    return table


def _stored(root: DocumentRootNode) -> tuple[DocumentRootNode, dict[str, TreeNode]]:
    """Counts words as ingestion counts tokens, then reads the document back
    as the store does: the root with its skeleton, every node by itself."""
    root.update_references()
    flat = list(root.flatten())
    IncludeTokenCountIntoNodesTransform.from_defaults(tokenizer=str.split)(flat)
    stored_root = DocumentRootNode.from_dict(json.loads(json.dumps(root.dict())))
    loaded = {
        node.id_: node.__class__.from_dict(
            json.loads(
                json.dumps(node.dict(include_parent=False, include_children=False))
            )
        )
        for node in flat
    }
    return stored_root, loaded


def _expand(
    root: DocumentRootNode, hit: TreeNode, budget: int
) -> tuple[set[str], int, list[str]]:
    """One hit's growth, its charge and its passages' LLM texts."""
    stored_root, loaded = _stored(root)
    partial_hit = stored_root.find_self_or_child_by_id(hit.id_)
    ids, charged = DocumentTreeExpander(partial_hit, budget).fill_window()
    processor = TreeExpansionReplacementPostProcessor.model_construct(
        node_component=None, collection="test"
    )
    passages = processor._process_node(
        NodeWithScore(node=loaded[hit.id_], score=0.5), stored_root, ids, loaded
    )
    return ids, charged, [p.node.get_content(MetadataMode.LLM) for p in passages]


def _rows(count: int) -> list[list[str]]:
    return [[f"r{at}", f"v{at} w{at}"] for at in range(count)]


def test_a_row_hit_renders_the_header_and_the_rows_it_picked() -> None:
    # The header "| A | B |" and "| - | - |" is 10 words, carried by the
    # first row (10 + 6); every other row is 6 words. The hit, row 5,
    # charges 6 and the header with its first row's count (16); one more
    # row fits (28), the next one doesn't: growth stops there, and nothing
    # else is printed.
    root = DocumentRootNode()
    table = _table(_rows(10), ["A", "B"])
    root.add_child(table)
    hit = table.children[5]

    ids, charged, texts = _expand(root, hit, 29)

    rows = [table.children.index(n) for n in table.children if n.id_ in ids]
    assert rows == [4, 5]
    assert charged == 6 + 16 + 6
    assert texts == ["\n| A | B |\n| - | - |\n| r4 | v4 w4 |\n| r5 | v5 w5 |\n\n"]
    assert sum(_words(text) for text in texts) <= charged


def test_a_table_hit_renders_its_first_rows_not_the_whole_table() -> None:
    root = DocumentRootNode()
    table = _table(_rows(100), ["A", "B"])
    root.add_child(table)

    ids, charged, texts = _expand(root, table, 16 + 6 * 3)

    rows = [table.children.index(n) for n in table.children if n.id_ in ids]
    assert rows == [0, 1, 2, 3]
    assert charged == 16 + 6 * 3
    assert sum(_words(text) for text in texts) <= charged
    assert "r4" not in "".join(texts)


def test_a_table_whose_header_and_first_row_dont_fit_adds_nothing() -> None:
    root = DocumentRootNode()
    table = _table(_rows(10), ["A", "B"])
    root.add_child(table)

    _, charged, texts = _expand(root, table, 15)

    assert charged == 0
    assert texts == []


def test_rendered_tables_stay_within_their_charge() -> None:
    # Random documents of text, sections and tables, random hits and
    # budgets: what every hit's passages print, in words, never exceeds
    # what its growth charged, as counted at ingestion.
    rng = random.Random(33)
    for _ in range(300):
        root = DocumentRootNode()
        parents: list[TreeNode] = [root]
        for at in range(rng.randrange(1, 8)):
            kind = rng.randrange(3)
            parent = rng.choice(parents)
            if kind == 0:
                parent.add_child(TextNode(text=" ".join(["w"] * rng.randrange(1, 9))))
            elif kind == 1:
                section = SectionNode(text=f"heading {at}")
                parent.add_child(section)
                parents.append(section)
            else:
                header = [f"h{c}" for c in range(rng.randrange(1, 5))]
                rows = [
                    [" ".join(["c"] * rng.randrange(1, 4)) for _ in header]
                    for _ in range(rng.randrange(1, 15))
                ]
                parent.add_child(_table(rows, header))
        nodes = list(root.flatten())[1:]
        hit = rng.choice(nodes)
        budget = rng.randrange(0, 120)

        _, charged, texts = _expand(root, hit, budget)

        assert charged <= budget
        assert sum(_words(text) for text in texts) <= charged, (budget, texts)
