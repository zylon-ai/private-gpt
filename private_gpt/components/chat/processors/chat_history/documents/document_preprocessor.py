import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import TYPE_CHECKING, Literal

from llama_index.core.base.llms.types import MessageRole
from llama_index.core.base.llms.types import TextBlock as LITextBlock
from llama_index.core.llms import ChatMessage
from pydantic import BaseModel

from private_gpt.components.chat.processors.chat_history.documents.document_images import (
    resolve_document_images,
)
from private_gpt.events.models import (
    DocumentBlock,
    ResultContentBlockType,
    TextBlock,
    from_tool_output,
)
from private_gpt.events.models._content_blocks import DocumentConverter
from private_gpt.settings.settings import TransformationReadersSettings

if TYPE_CHECKING:
    from private_gpt.events.models import (
        BinaryBlock,
    )


def extract_document_blocks(message: ChatMessage) -> list[DocumentBlock]:
    documents_blocks: list[DocumentBlock] = list(
        message.additional_kwargs.get("document", [])
    )
    legacy_binary_blocks: list[BinaryBlock] = list(
        message.additional_kwargs.get("binary", [])
    )
    if legacy_binary_blocks:
        documents_blocks.extend(
            [
                legacy_binary_block.to_document_block()
                for legacy_binary_block in legacy_binary_blocks
            ]
        )

    return documents_blocks


class DocumentProcessingStatus(BaseModel):
    status: Literal["processing", "completed", "failed"]
    doc_index: int
    reference: str | None = None
    content: str | list[ResultContentBlockType] | None = None
    error_detail: str | None = None


class DocumentProcessingResponse(BaseModel):
    message: ChatMessage | None = None
    processing_status: DocumentProcessingStatus | None = None
    chat_history: list[ChatMessage] | None = None


async def _process_document(
    doc_block: DocumentBlock,
    convert_service: DocumentConverter,
    image_description: TransformationReadersSettings | None = None,
) -> LITextBlock:
    text = await asyncio.to_thread(doc_block.source.to_text, convert_service)
    if not text:
        raise ValueError(
            f"No content could be extracted from document source "
            f"(type={doc_block.source.type!r})."
        )
    text = await resolve_document_images(text, image_description)

    parts: list[str] = []
    if doc_block.title:
        parts.append(f"Title: {doc_block.title}")
    if doc_block.context:
        parts.append(f"Context: {doc_block.context}")
    parts.append(text)

    return LITextBlock(text="\n\n".join(parts))


async def preprocess_document_message(
    message: ChatMessage,
    convert_service: DocumentConverter,
    max_concurrency: int | None = None,
    return_type: Literal["user_message", "tool_result"] = "user_message",
    image_description: TransformationReadersSettings | None = None,
) -> AsyncGenerator[DocumentProcessingResponse, None]:
    """Preprocess a message by converting DocumentBlock sources in parallel.

    max_concurrency limits how many documents are converted simultaneously.
    -1 (default) means unlimited. image_description, when set, describes the
    images embedded in the documents; otherwise they become placeholders.
    """
    document_blocks = extract_document_blocks(message)
    if not document_blocks:
        yield DocumentProcessingResponse(message=message)
        return

    n = len(document_blocks)
    remaining_kwargs = {
        k: v
        for k, v in message.additional_kwargs.items()
        if k not in {"document", "binary"}
    }
    for i in range(n):
        filename = document_blocks[i].title
        yield DocumentProcessingResponse(
            processing_status=DocumentProcessingStatus(
                status="processing", doc_index=i, reference=filename
            )
        )

    semaphore = (
        asyncio.Semaphore(max_concurrency)
        if max_concurrency and max_concurrency > 0
        else None
    )

    consumer: asyncio.Task | None = None
    cancel_count = 0

    async def _bounded(doc: DocumentBlock) -> LITextBlock:
        if semaphore is not None:
            async with semaphore:
                # A released slot can wake us before the cancelled consumer
                # resumes to drain the group.
                if consumer is not None and consumer.cancelling() > cancel_count:
                    raise asyncio.CancelledError
                return await _process_document(doc, convert_service, image_description)
        return await _process_document(doc, convert_service, image_description)

    tasks = [asyncio.create_task(_bounded(doc)) for doc in document_blocks]
    converted_blocks: list[LITextBlock] = []
    try:
        for i, task in enumerate(tasks):
            # A direct await would cancel one worker and free its slot before
            # we can cancel the queued conversions together.
            reference = document_blocks[i].title
            consumer = asyncio.current_task()
            cancel_count = consumer.cancelling() if consumer else 0
            await asyncio.wait({task})
            consumer = None
            try:
                result = task.result()
            except (Exception, asyncio.CancelledError) as exc:
                yield DocumentProcessingResponse(
                    processing_status=DocumentProcessingStatus(
                        status="failed",
                        doc_index=i,
                        reference=reference,
                        error_detail="" if task.cancelled() else str(exc),
                    )
                )
                converted_blocks.append(
                    LITextBlock(
                        text=(
                            "The user has included document(s) in their message. "
                            "However, we were unable to process the document content. "
                            "Please inform the user that document processing failed."
                        )
                    )
                )
            else:
                content: list[ResultContentBlockType] = (
                    [TextBlock(text=f"Converted document {i + 1} of {n}.")]
                    if return_type == "user_message"
                    else from_tool_output(result)
                )
                yield DocumentProcessingResponse(
                    processing_status=DocumentProcessingStatus(
                        status="completed",
                        doc_index=i,
                        reference=reference,
                        content=content,
                    )
                )
                converted_blocks.append(result)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    final_blocks = list(message.blocks)
    if return_type == "user_message":
        final_blocks.extend(
            [
                LITextBlock(
                    text="The following document has been included after "
                    "processing the binary and convert into markdown: \n\n" + block.text
                )
                for block in converted_blocks
            ]
        )

    yield DocumentProcessingResponse(
        message=ChatMessage(
            role=message.role,
            blocks=final_blocks,
            additional_kwargs=remaining_kwargs,
        )
    )


async def preprocess_document_history(
    chat_history: list[ChatMessage] | None,
    convert_service: DocumentConverter,
    max_concurrency: int | None = None,
    return_type: Literal["user_message", "tool_result"] = "user_message",
    image_description: TransformationReadersSettings | None = None,
) -> AsyncGenerator[DocumentProcessingResponse, None]:
    """Preprocess documents in the last user message only.

    Document blocks are stripped from all other history messages.
    """
    if not chat_history:
        yield DocumentProcessingResponse(chat_history=chat_history)
        return

    if not any(extract_document_blocks(msg) for msg in chat_history):
        yield DocumentProcessingResponse(chat_history=chat_history)
        return

    if chat_history[-1].role != MessageRole.USER:
        yield DocumentProcessingResponse(chat_history=chat_history)
        return

    is_last_user_message = True
    preprocessed_history: list[ChatMessage] = []

    for message in reversed(chat_history):
        if message.role == MessageRole.USER and is_last_user_message:
            responses = preprocess_document_message(
                message,
                convert_service=convert_service,
                max_concurrency=max_concurrency,
                return_type=return_type,
                image_description=image_description,
            )
            async with aclosing(responses):
                async for response in responses:
                    if response.processing_status is not None:
                        yield response
                    if response.message is not None:
                        preprocessed_history.append(response.message)
            is_last_user_message = False
        else:
            remaining_kwargs = {
                k: v
                for k, v in message.additional_kwargs.items()
                if k not in {"document", "binary"}
            }
            preprocessed_history.append(
                ChatMessage(
                    role=message.role,
                    blocks=message.blocks,
                    additional_kwargs=remaining_kwargs,
                )
            )

    yield DocumentProcessingResponse(chat_history=list(reversed(preprocessed_history)))
