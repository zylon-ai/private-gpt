"""Count a table's passage pieces at ingestion (BUG-43).

A table is stored as a table node and a node per row, each row counted as it
prints in the whole table. A passage of some of its rows prints pieces no
row's count holds by itself: the description block and header before its
first row, the blank line after its last. This transform counts each piece on
its own, with the tokenizer that counts `token_count`, into the table node's
metadata (`TableNode.counted_pieces`), so that tree expansion charges such a
passage exactly what it prints. A table stored without them keeps the
charge it had before (`TableCosts`).
"""

from collections.abc import Sequence

from llama_index.core.schema import BaseNode

from private_gpt.components.ingest.transformations.include_token_count_to_nodes_transform import (
    IncludeTokenCountIntoNodesTransform,
)
from private_gpt.components.readers.nodes.table_node import TableNode


class IncludeTableTokenCountsTransform(IncludeTokenCountIntoNodesTransform):
    """Counts each table's passage pieces, as its base counts each node."""

    @classmethod
    def _group_by_content(
        cls, nodes: Sequence[BaseNode]
    ) -> dict[str, list[tuple[BaseNode, str]]]:
        groups: dict[str, list[tuple[BaseNode, str]]] = {}
        for node in nodes:
            if isinstance(node, TableNode):
                for key, piece in node.counted_pieces().items():
                    groups.setdefault(piece, []).append((node, key))
        return groups
