import asyncio
import codecs
import logging
from collections.abc import AsyncIterator, Iterable, Iterator
from pathlib import Path
from typing import Any

from llama_index.core.schema import BaseNode, Document, TransformComponent

from private_gpt.components.ingest.transformations.combine_tree_transform import (
    CombineTreeTransform,
)
from private_gpt.components.ingest.transformations.create_llama_index_relationships_transform import (
    CreateLlamaIndexRelationshipsTransform,
)
from private_gpt.components.ingest.transformations.flatten_tree_nodes_transform import (
    FlattenTreeNodesTransform,
)
from private_gpt.components.ingest.transformations.include_table_token_counts_transform import (
    IncludeTableTokenCountsTransform,
)
from private_gpt.components.ingest.transformations.include_token_count_to_nodes_transform import (
    IncludeTokenCountIntoNodesTransform,
)
from private_gpt.components.ingest.transformations.markdown_normalization_transform import (
    MarkdownNormalizerTransform,
)
from private_gpt.components.ingest.transformations.markdown_to_tree_transform import (
    MarkdownTreeNodeParser,
)
from private_gpt.components.ingest.transformations.refresh_tree_node_transform import (
    RefreshTreeNodeTransform,
)
from private_gpt.components.ingest.transformations.sentence_tree_node_parser import (
    SentenceTreeNodeParser,
)
from private_gpt.components.ingest.utils import FileInfo, media_kind
from private_gpt.components.readers.base_reader import IngestionReader
from private_gpt.settings.settings import settings

debug_mode = settings().server.debug_mode

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG if debug_mode else logging.INFO)


# latin-1 decodes every byte, so cp1252 has to be tried before it: the other
# way round, cp1252's quotes, dashes and euro sign come back as C1 controls.
SUPPORTED_ENCODINGS = [
    "utf-8",
    "cp1252",
    "ascii",
    "latin-1",
    "ISO-8859-1",
    "windows-1252",
]


class TextReader(IngestionReader):
    def _process_content(self, content: str) -> str:
        """Process the content of the document.

        This method can be overridden to apply custom processing.
        """
        # Default implementation does nothing, just returns the content
        return content

    def lazy_document_load(
        self,
        file_path: Path,
        encoding: str | None = None,
        extra_info: dict[str, Any] | None = None,
    ) -> Iterator[BaseNode]:
        # Latin-1 decodes any byte at all, so without this an image or an
        # archive "succeeds" and comes back as pages of garbage text.
        with open(file_path, "rb") as file:
            head = file.read(8192)
        # UTF-16 stores a NUL byte in every ASCII character, so its
        # byte-order mark is checked before the NUL test for binary data.
        is_utf16 = head.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
        if not is_utf16 and (b"\x00" in head or media_kind(head) is not None):
            raise RuntimeError(f"{file_path.name} is binary, not a text file.")

        encoding = encoding.lower() if encoding else None
        encodings = ["utf-16"] if is_utf16 else SUPPORTED_ENCODINGS.copy()

        if encoding and encoding.lower() not in [
            e.lower() for e in SUPPORTED_ENCODINGS
        ]:
            if encoding in encodings:
                encodings.remove(encoding)
            encodings.insert(0, encoding)

        for enc in encodings:
            try:
                with open(file_path, encoding=enc) as file:
                    content = file.read()

                # Convert content to utf-8
                content = content.encode("utf-8").decode("utf-8")

                # Process content
                content = self._process_content(content)

                # Create and yield the document
                yield Document(
                    text=content,
                    extra_info=extra_info if extra_info is not None else {},
                )
                return
            except UnicodeDecodeError:
                continue  # Try next encoding

    async def lazy_load_data(
        self,
        file_info: FileInfo,
        extra_info: dict[str, Any] | None = None,
        execute_transformations: bool = True,
        *args: Any,
        **load_kwargs: Any,
    ) -> AsyncIterator[BaseNode]:
        del args, load_kwargs
        reader_name = self.__class__.__name__
        logger.debug(
            "Starting %s parsing of file: %s", reader_name, file_info.file_name
        )
        with self._timed_phase("parsing", file_info.file_name):
            documents = await asyncio.to_thread(
                lambda: list(
                    self.lazy_document_load(
                        file_path=file_info.file_data,
                        encoding=file_info.encoding,
                        extra_info=extra_info,
                    )
                )
            )
        logger.debug(
            "Finished %s parsing of file: %s.",
            reader_name,
            file_info.file_name,
        )
        if not execute_transformations:
            logger.debug(
                "Skipping transformations for file: %s",
                file_info.file_name,
            )
            for document in documents:
                yield document
            return

        logger.debug(
            "Starting %s transformations of file: %s",
            reader_name,
            file_info.file_name,
        )

        transformed_nodes = await self._run_transformations_with_timing(
            documents, self._tranformations(), file_info.file_name
        )

        for node in transformed_nodes:
            yield node
        logger.debug(
            "Finished %s parsing and transformations of file: %s",
            reader_name,
            file_info.file_name,
        )

    def _tranformations(self) -> Iterable[TransformComponent]:
        # Remove header and footer
        # yield RemoveHeaderAndFooterTransform.from_defaults()
        # Normalize markdown indentation
        yield MarkdownNormalizerTransform.from_defaults()
        # Merge continuation content into the same page
        # yield MakeContinuationMarkdownTransform.from_defaults()
        # Convert markdown to tree nodes
        yield MarkdownTreeNodeParser.from_defaults(
            include_metadata=True,
        )
        # Create text chunks from the tree nodes
        yield SentenceTreeNodeParser.from_defaults(
            # Include metadata in the nodes
            # generated from the text chunks
            include_metadata=True,
            # We cannot include previous/next relationships as we are not
            # working with a plain list
            include_prev_next_rel=False,
        )
        # Combine all pages into a single document
        yield CombineTreeTransform.from_defaults()
        # Flatten the tree nodes
        yield FlattenTreeNodesTransform.from_defaults()
        # Create relationships between nodes (Legacy). Equivalent to the
        # include_prev_next_rel in SentenceTreeNodeParser
        yield CreateLlamaIndexRelationshipsTransform.from_defaults()
        # Include token length as metadata
        yield IncludeTokenCountIntoNodesTransform.from_defaults()
        # And each table's passage pieces, with the same tokenizer (BUG-36)
        yield IncludeTableTokenCountsTransform.from_defaults()
        # Be sure that references are right
        yield RefreshTreeNodeTransform.from_defaults()
