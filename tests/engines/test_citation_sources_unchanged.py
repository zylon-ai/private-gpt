"""Formatting a tool's context prompt leaves its sources unchanged."""

from llama_index.core.schema import NodeWithScore

from private_gpt.components.chunk.models import Chunk
from private_gpt.components.engines.citations.types import Document
from private_gpt.components.readers.nodes.text_node import TextNode
from private_gpt.events.models._content_blocks import SourceBlock
from private_gpt.events.models._converters import from_tool_output


def _node(text: str, score: float) -> NodeWithScore:
    node = TextNode(
        text=text,
        metadata={
            "title": "Leave",
            "page": 2,
            "file_name": "handbook.md",
            "artifact_id": "handbook",
            "collection": "lab",
        },
    )
    return NodeWithScore(node=node, score=score)


def test_the_semantic_search_tool_answers_its_sources_as_chunks() -> None:
    # The tool answers its nodes as sources (`from_tool_output`), then
    # formats its context prompt from them with `Document.from_source`
    # (semantic_search_builder.py, `_sync_format_result`). The sources it
    # answers must stay what `Chunk.from_node` built: the prompt's document
    # metadata (file_name, artifact_id, collection, score) is the prompt's.
    nodes = [_node("first", 0.9), _node("second", 0.4)]
    blocks = from_tool_output(nodes)
    documents = [
        Document.from_source(source)
        for block in blocks
        if isinstance(block, SourceBlock)
        for source in block.sources
    ]

    sources = [source for block in blocks for source in block.sources]
    assert [source.model_dump() for source in sources] == [
        Chunk.from_node(node).model_dump() for node in nodes
    ]
    # The documents keep the merged metadata the prompt prints.
    assert documents[0]._metadata is not None
    assert documents[0]._metadata["file_name"] == "handbook.md"
    assert documents[0]._metadata["score"] == 0.9
