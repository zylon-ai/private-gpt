"""A table's passage is charged exactly what it prints (BUG-43).

A table is stored as a table node and a node per row, each row counted as it
prints in the whole table: the first row's count holds the header, the last
row's the blank line after it. Ingestion now also counts, with the same
tokenizer, the pieces a passage of some rows prints that no row's count holds
by itself (`IncludeTableTokenCountsTransform`): the description block, the
header, the blank line after the last row printed, the first and last rows'
own lines. Growth charges the description and header with the first row
picked of a table, each row its line, the blank line with the second row;
the passage prints the description above the header. A table counted before
keeps BUG-33's charge and prints no description.

Every test runs with two tokenizers: whitespace words, and a byte-level BPE
trained here, which counts a line break and a blank line as one token each,
so a sum over lines isn't the count of their concatenation.
"""

import json
import random
from collections.abc import Callable

import pandas as pd
import pytest
from llama_index.core.schema import MetadataMode, NodeWithScore
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from private_gpt.components.ingest.metadata_helper import MetadataNode
from private_gpt.components.ingest.transformations.include_table_token_counts_transform import (
    IncludeTableTokenCountsTransform,
)
from private_gpt.components.ingest.transformations.include_token_count_to_nodes_transform import (
    IncludeTokenCountIntoNodesTransform,
)
from private_gpt.components.postprocessor.tree_expansion.document_expander import (
    DocumentTreeExpander,
    described_tables,
)
from private_gpt.components.postprocessor.tree_expansion.tree_expansion_replacement_post_processor import (
    ExpansionResult as Subtree,
)
from private_gpt.components.postprocessor.tree_expansion.tree_expansion_replacement_post_processor import (
    TreeExpansionReplacementPostProcessor,
)
from private_gpt.components.readers.nodes.document_node import DocumentRootNode
from private_gpt.components.readers.nodes.table_node import (
    TABLE_FOOTER,
    TableNode,
    TableRowNode,
)
from private_gpt.components.readers.nodes.text_node import TextNode
from private_gpt.components.readers.nodes.tree_node import TreeMetadataMode, TreeNode
from private_gpt.components.readers.nodes.v2.document_node_v2 import (
    DocumentRootNodeV2,
)

Count = Callable[[str], list]


def _bpe() -> Count:
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    corpus = [
        "| A | B |\n| - | - |\n| r1 | v1 w1 |\n\n",
        "Table description: \na table of things\nContent: \n",
        "some words and more words\n\n",
    ] * 20
    tokenizer.train_from_iterator(
        corpus,
        trainers.BpeTrainer(
            vocab_size=300,
            special_tokens=["[UNK]"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    return lambda text: tokenizer.encode(text).ids


TOKENIZERS = {"words": str.split, "bpe": _bpe()}


def test_the_bpe_is_not_additive_across_a_line_break() -> None:
    count = TOKENIZERS["bpe"]
    assert len(count("| r1 | v1 w1 |\n\n")) != len(count("| r1 | v1 w1 |\n")) + len(
        count("\n")
    )


def _table(
    rows: list[list[str]], header: list[str], description: str | None
) -> TableNode:
    table = TableNode(df=pd.DataFrame(rows, columns=header), description=description)
    for row in rows:
        table.add_child(TableRowNode(header=header, content=row))
    return table


def _stored(
    root: DocumentRootNode, count: Count, pieces: bool = True
) -> tuple[DocumentRootNode, dict[str, TreeNode]]:
    """Counts as ingestion counts (`pieces`: since BUG-43, with each table's
    pieces), then reads the document back as the store does: the root with
    its skeleton, every node by itself."""
    root.update_references()
    flat = list(root.flatten())
    IncludeTokenCountIntoNodesTransform.from_defaults(tokenizer=count)(flat)
    if pieces:
        IncludeTableTokenCountsTransform.from_defaults(tokenizer=count)(flat)
    stored_root = root.__class__.from_dict(json.loads(json.dumps(root.dict())))
    loaded = {
        node.id_: node.__class__.from_dict(
            json.loads(
                json.dumps(node.dict(include_parent=False, include_children=False))
            )
        )
        for node in flat
    }
    return stored_root, loaded


def _passages(
    stored_root: DocumentRootNode,
    loaded: dict[str, TreeNode],
    hit_id: str,
    ids: set[str],
) -> list[str]:
    """A growth's passages' LLM texts, its tables read with it as the
    post-processor reads them."""
    processor = TreeExpansionReplacementPostProcessor.model_construct(
        node_component=None, collection="test"
    )
    picked = [n for n in stored_root.flatten() if n.id_ in ids]
    passages = processor._process_node(
        NodeWithScore(node=loaded[hit_id], score=0.5),
        stored_root,
        ids | described_tables(picked),
        loaded,
    )
    return [p.node.get_content(MetadataMode.LLM) for p in passages]


def _expand(
    root: DocumentRootNode, hit: TreeNode, budget: int, count: Count
) -> tuple[set[str], int, list[str]]:
    stored_root, loaded = _stored(root, count)
    ids, charged = DocumentTreeExpander(
        stored_root.find_self_or_child_by_id(hit.id_), budget
    ).fill_window()
    return ids, charged, _passages(stored_root, loaded, hit.id_, ids)


def _pieces(root: DocumentRootNode, ids: set[str]) -> list[str]:
    """What a passage of these picked nodes of a document of texts and
    tables prints, piece by piece: a text its view, a table its description
    block and header before its first picked row, each picked row's line, and
    the blank line after the last when it picked two rows or more."""
    pieces: list[str] = []
    for node in root.children:
        if isinstance(node, TableNode):
            rows = [row for row in node.children if row.id_ in ids]
            if not rows:
                continue
            first_view = node.children[0].get_content(TreeMetadataMode.RAG)
            header = first_view[: len(first_view) - len(node.children[0].cells_text())]
            pieces.extend([node.description_text() or "", header])
            pieces.extend(row.cells_text() for row in rows)
            if len(rows) >= 2:
                pieces.append(TABLE_FOOTER)
        elif node.id_ in ids:
            pieces.append(node.get_content(TreeMetadataMode.RAG))
    return [piece for piece in pieces if piece]


def _rows(count: int) -> list[list[str]]:
    return [[f"r{at}", f"v{at} w{at}"] for at in range(count)]


@pytest.mark.parametrize("name", TOKENIZERS)
def test_a_row_hit_is_charged_its_description_header_and_rows_exactly(
    name: str,
) -> None:
    # Before, row 5's passage was charged the first row's whole count for its
    # header (over by the first row's line) and printed no description.
    count = TOKENIZERS[name]
    root = DocumentRootNodeV2()
    table = _table(_rows(10), ["A", "B"], "a table")
    root.add_child(table)
    hit = table.children[5]
    description = "Table description: \na table\nContent: \n"
    header = "\n| A | B |\n| - | - |\n"
    cost = len(count(description)) + len(count(header))
    row = len(count("| r5 | v5 w5 |\n"))
    footer = len(count(TABLE_FOOTER))

    # The description, header and two rows with the blank line fit, a third
    # row doesn't: growth stops there.
    ids, charged, texts = _expand(root, hit, cost + 2 * row + footer, count)

    rows = [table.children.index(n) for n in table.children if n.id_ in ids]
    assert rows == [4, 5]
    assert charged == cost + 2 * row + footer
    assert texts == [
        description + header + "| r4 | v4 w4 |\n| r5 | v5 w5 |\n" + TABLE_FOOTER
    ]


@pytest.mark.parametrize("name", TOKENIZERS)
def test_a_table_hit_prints_its_description_above_its_first_rows(name: str) -> None:
    count = TOKENIZERS[name]
    root = DocumentRootNodeV2()
    table = _table(_rows(100), ["A", "B"], "a table")
    root.add_child(table)
    stored_root, _ = _stored(root, count)
    opening = sum(
        stored_root.children[0].metadata[key]
        for key in (
            MetadataNode.TABLE_DESCRIPTION_TOKEN_COUNT.value,
            MetadataNode.TABLE_HEADER_TOKEN_COUNT.value,
        )
    )
    rows = sum(len(count(f"| r{at} | v{at} w{at} |\n")) for at in range(3))
    budget = opening + rows + len(count(TABLE_FOOTER))

    ids, charged, texts = _expand(root, table, budget, count)

    picked = [table.children.index(n) for n in table.children if n.id_ in ids]
    assert picked == [0, 1, 2]
    assert charged == budget
    assert texts[0].startswith("Table description: \na table\nContent: \n\n| A | B |")
    assert "r3" not in "".join(texts)


@pytest.mark.parametrize("name", TOKENIZERS)
def test_a_table_whose_description_header_and_first_row_dont_fit_adds_nothing(
    name: str,
) -> None:
    count = TOKENIZERS[name]
    root = DocumentRootNodeV2()
    table = _table(_rows(10), ["A", "B"], "a table")
    root.add_child(table)
    description = "Table description: \na table\nContent: \n"
    header = "\n| A | B |\n| - | - |\n"
    budget = len(count(description + header)) + len(count("| r0 | v0 w0 |\n")) - 1

    for hit in (table, table.children[0], table.children[6]):
        ids, charged, texts = _expand(root, hit, budget, count)

        assert not [n for n in table.children if n.id_ in ids]
        assert charged == 0
        assert texts == []


@pytest.mark.parametrize("name", TOKENIZERS)
def test_merged_growths_charge_a_tables_description_and_header_once(
    name: str,
) -> None:
    # Two growths of rows of one table, sharing rows but not its first:
    # before, merging subtracted only the shared rows, and the merged passage,
    # printing the header once, was charged it twice.
    count = TOKENIZERS[name]
    root = DocumentRootNodeV2()
    table = _table(_rows(20), ["A", "B"], "a table")
    root.add_child(table)
    stored_root, loaded = _stored(root, count)
    hits = [table.children[8], table.children[11]]
    row = len(count("| r10 | v10 w10 |\n"))
    opening = len(count("Table description: \na table\nContent: \n")) + len(
        count("\n| A | B |\n| - | - |\n")
    )
    budget = opening + 4 * row + len(count(TABLE_FOOTER))
    grown = [
        DocumentTreeExpander(
            stored_root.find_self_or_child_by_id(hit.id_), budget
        ).fill_window()
        for hit in hits
    ]
    assert grown[0][0] & grown[1][0]
    processor = TreeExpansionReplacementPostProcessor.model_construct(
        node_component=None, collection="test", overlap_threshold=0
    )

    merged, emptied = processor._merge_subtrees(
        [Subtree(node_ids=ids, token_count=charged) for ids, charged in grown],
        [stored_root, stored_root],
    )

    assert emptied.node_ids == set()
    texts = _passages(stored_root, loaded, hits[0].id_, merged.node_ids)
    assert texts[0].count("Table description:") == 1
    assert merged.token_count == sum(
        len(count(piece)) for piece in _pieces(root, merged.node_ids)
    )


@pytest.mark.parametrize("name", TOKENIZERS)
def test_a_table_counted_before_keeps_its_charge_and_prints_no_description(
    name: str,
) -> None:
    # A document ingested before BUG-43 stores no piece counts: the header
    # is charged as the first row's whole count, the description not printed.
    count = TOKENIZERS[name]
    root = DocumentRootNodeV2()
    table = _table(_rows(10), ["A", "B"], "a table")
    root.add_child(table)
    stored_root, loaded = _stored(root, count, pieces=False)
    assert not any(
        key.endswith("_token_count") and key != MetadataNode.TOKEN_COUNT.value
        for node in stored_root.flatten()
        for key in node.metadata
    )
    first = len(count("\n| A | B |\n| - | - |\n| r0 | v0 w0 |\n"))
    row = len(count("| r5 | v5 w5 |\n"))
    hit = table.children[5]

    ids, charged = DocumentTreeExpander(
        stored_root.find_self_or_child_by_id(hit.id_), first + 2 * row
    ).fill_window()

    assert [table.children.index(n) for n in table.children if n.id_ in ids] == [4, 5]
    assert charged == first + 2 * row
    texts = _passages(stored_root, loaded, hit.id_, ids)
    assert texts == ["\n| A | B |\n| - | - |\n| r4 | v4 w4 |\n| r5 | v5 w5 |\n\n"]


def test_a_roots_skeleton_keeps_its_tables_piece_counts() -> None:
    # Growth reads a document's skeleton, never its table nodes: the v2
    # skeleton keeps a table's piece counts beside its `token_count`, and
    # a v1 one keeps every node's metadata.
    for root in (DocumentRootNodeV2(), DocumentRootNode()):
        table = _table(_rows(3), ["A", "B"], "a table")
        root.add_child(table)
        stored_root, loaded = _stored(root, str.split)

        skeleton_table = stored_root.children[0]
        assert {
            key: skeleton_table.metadata[key]
            for key in skeleton_table.metadata
            if key != MetadataNode.TOKEN_COUNT.value
        } == {
            MetadataNode.TABLE_DESCRIPTION_TOKEN_COUNT.value: 5,
            MetadataNode.TABLE_HEADER_TOKEN_COUNT.value: 10,
            MetadataNode.TABLE_FOOTER_TOKEN_COUNT.value: 0,
            MetadataNode.TABLE_FIRST_ROW_TOKEN_COUNT.value: 6,
            MetadataNode.TABLE_LAST_ROW_TOKEN_COUNT.value: 6,
        }
        assert loaded[table.id_].metadata == table.metadata


@pytest.mark.parametrize("name", TOKENIZERS)
def test_passages_of_tables_are_charged_exactly_what_they_print(name: str) -> None:
    # Random documents of texts and tables, with and without descriptions,
    # random hits and budgets: every growth is charged exactly the counts of
    # the pieces its passage prints, and its passage prints exactly those
    # pieces; no row is cut.
    count = TOKENIZERS[name]
    rng = random.Random(36)
    for _ in range(300):
        root = DocumentRootNodeV2()
        for _ in range(rng.randrange(1, 6)):
            if rng.randrange(2):
                root.add_child(
                    TextNode(text=" ".join(["w"] * rng.randrange(1, 9)) + "\n\n")
                )
            else:
                header = [f"h{c}" for c in range(rng.randrange(1, 5))]
                rows = [
                    [" ".join(["c"] * rng.randrange(1, 4)) for _ in header]
                    for _ in range(rng.randrange(1, 15))
                ]
                description = rng.choice([None, "a table", "rows of c"])
                root.add_child(_table(rows, header, description))
        nodes = list(root.flatten())[1:]
        hit = rng.choice(nodes)
        budget = rng.randrange(0, 160)

        ids, charged, texts = _expand(root, hit, budget, count)

        pieces = _pieces(root, ids)
        # Reached when the whole document fits, the root, which prints
        # nothing of its own, is charged its children's counts again: the
        # walk's own rule, not a table's.
        root_charge = root.token_count if root.id_ in ids else 0
        assert charged <= budget
        assert "".join(texts) == "".join(pieces), (budget, texts, pieces)
        assert charged == root_charge + sum(len(count(p)) for p in pieces), (
            budget,
            texts,
        )
