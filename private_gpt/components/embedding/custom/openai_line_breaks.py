"""OpenAI and OpenAI-compatible embeddings that send each text as it is.

llama-index's ``OpenAIEmbedding`` (and ``OpenAILikeEmbedding``, its subclass)
replaces every line break of a text with a space before sending it
(``get_embedding``, ``aget_embedding``, ``get_embeddings``,
``aget_embeddings`` of ``llama_index/embeddings/openai/base.py``): documents
and queries were embedded without their line breaks, so a table's rows or a
list's items ran together. Texts are embedded as they are, line breaks
included.
"""

from typing import Any

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.embeddings.openai.base import (  # ty:ignore[unresolved-import]
    OpenAIEmbedding,
)


class _LineBreaksKept(OpenAIEmbedding):
    """The six embedding calls of ``OpenAIEmbedding``, minus the replacement.

    Each sends its texts in one request, with the client, engine, retries and
    extra arguments the library's own calls use.
    """

    def _embed(self, texts: list[str], engine: str) -> list[list[float]]:
        client = self._get_client()

        @self._create_retry_decorator()
        def create() -> Any:
            return client.embeddings.create(
                input=texts, model=engine, **self.additional_kwargs
            )

        return [data.embedding for data in create().data]

    async def _aembed(self, texts: list[str], engine: str) -> list[list[float]]:
        aclient = self._get_aclient()

        @self._create_retry_decorator()
        async def create() -> Any:
            return await aclient.embeddings.create(
                input=texts, model=engine, **self.additional_kwargs
            )

        return [data.embedding for data in (await create()).data]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed([query], self._query_engine)[0]

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return (await self._aembed([query], self._query_engine))[0]

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed([text], self._text_engine)[0]

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return (await self._aembed([text], self._text_engine))[0]

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, self._text_engine)

    async def _aget_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return await self._aembed(texts, self._text_engine)


_KEPT: dict[type, type] = {}


def keep_line_breaks(embedding: BaseEmbedding) -> BaseEmbedding:
    """The same embedding, sending its texts with their line breaks.

    The factories build the library's own classes, then call this: the
    instance becomes the matching subclass that overrides only the embedding
    calls (its fields and clients, set by the library's ``__init__``, stay as
    they are; the subclass adds none, so changing the instance's class is
    safe). An embedding of another class is returned as it is.
    """
    cls = type(embedding)
    if not isinstance(embedding, OpenAIEmbedding) or issubclass(cls, _LineBreaksKept):
        return embedding
    if cls not in _KEPT:
        _KEPT[cls] = type(cls.__name__, (_LineBreaksKept, cls), {})
    embedding.__class__ = _KEPT[cls]
    return embedding
