from llama_index.core import VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding

from private_gpt.artifact_index.base_artifact_index import ExtendIndex
from private_gpt.components.readers.nodes.text_node import TextNode

# The first value of the vector each text is embedded as.
_VALUES = {"alpha": 1.0, "gamma": 3.0}


class _NamingEmbedding(BaseEmbedding):
    """A vector whose first value names the text it embedded."""

    def _get_text_embedding(self, text: str) -> list[float]:
        return [_VALUES[text], 0.0]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._get_text_embedding(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_text_embedding(query)


def _extend_index() -> ExtendIndex:
    source = VectorStoreIndex(nodes=[], embed_model=_NamingEmbedding())
    return ExtendIndex(source=source, embed_size=2)


def _nodes() -> list[TextNode]:
    """A node with nothing to embed between two that have a text."""
    return [
        TextNode(id_="first", text="alpha"),
        TextNode(id_="empty", text=""),
        TextNode(id_="third", text="gamma"),
    ]


_EXPECTED = {"first": [1.0, 0.0], "empty": [0.0, 0.0], "third": [3.0, 0.0]}


def test_each_node_gets_the_vector_of_its_own_text() -> None:
    """A node with nothing to embed gets the zero vector, and the nodes after
    it keep their own vectors instead of the next node's."""
    embedded = _extend_index()._get_node_with_embedding(_nodes(), False)

    assert {node.node_id: node.embedding for node in embedded} == _EXPECTED


async def test_each_node_gets_the_vector_of_its_own_text_async() -> None:
    embedded = await _extend_index()._aget_node_with_embedding(_nodes(), False)

    assert {node.node_id: node.embedding for node in embedded} == _EXPECTED
