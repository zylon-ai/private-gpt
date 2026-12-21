import asyncio
import contextlib
import inspect
from collections.abc import AsyncGenerator
from typing import Any

from injector import inject, singleton
from pydantic import BaseModel

from private_gpt.components.streaming.providers.models import StreamStatus
from private_gpt.components.streaming.stream.event_handler import EventHandler
from private_gpt.components.streaming.stream_component import StreamComponent
from private_gpt.components.streaming.tasks.task_manager import TaskManager


@singleton
class StreamProcessor:
    """Processes event streams and stores minimal data in Redis."""

    @inject
    def __init__(
        self,
        stream_component: StreamComponent,
        task_manager: TaskManager,
    ):
        self.stream_service = stream_component.stream
        self.task_manager = task_manager

    async def process_stream(
        self,
        correlation_id: str,
        stream_type: str,
        event_generator: AsyncGenerator[BaseModel, None],
        event_handler: EventHandler,
        metadata: dict[str, Any] | None = None,
        mark_completed: bool = True,
    ) -> None:
        """Process a stream of events and push to Redis."""
        try:
            await self.stream_service.update_stream_status(
                correlation_id,
                StreamStatus.PENDING,
                metadata=metadata,
            )

            is_processing = False
            # Adaptive batching, no timer: the first event of a burst is
            # written at once; events produced while that write is in flight
            # go out together in the next pipeline. An idle stream keeps
            # per-token latency; a loaded API does fewer, larger XADD
            # pipelines instead of one round trip per token.
            pending: list[str] = []
            writer: asyncio.Task[None] | None = None

            async def write_pending() -> None:
                while pending:
                    batch = pending[:]
                    pending.clear()
                    await self.stream_service.push_events(correlation_id, batch)

            try:
                async for event in event_generator:
                    if self.task_manager.is_cancelled(correlation_id):
                        raise asyncio.CancelledError(
                            f"Stream processing for {correlation_id} has been cancelled."
                        )

                    if not is_processing:
                        # Do a lazy initialization of processing status.
                        current_status = await event_handler.get_current_status(event)
                        if (
                            current_status is not None
                            and current_status >= StreamStatus.PROCESSING
                        ):
                            # Flush first: the status must not overtake events.
                            if writer is not None:
                                await writer
                            # Don't submit current status since
                            # the current event has not been processed yet.
                            await self.stream_service.update_stream_status(
                                correlation_id,
                                StreamStatus.PROCESSING,
                            )
                            is_processing = True

                    # Inline: a thread hop per token cost more than serializing.
                    pending.append(event_handler.serialize(event))
                    if writer is None or writer.done():
                        if writer is not None:
                            writer.result()  # surface a failed write
                        writer = asyncio.create_task(write_pending())
                if writer is not None:
                    await writer
                    writer = None
            finally:
                if writer is not None and not writer.done():
                    writer.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await writer

            if mark_completed:
                await self.stream_service.update_stream_status(
                    correlation_id,
                    StreamStatus.COMPLETED,
                )

        except asyncio.CancelledError:
            await self.stream_service.update_stream_status(
                correlation_id,
                StreamStatus.CANCELLED,
            )
            await self._handle_cancellation(correlation_id, event_generator)
            raise
        except Exception as e:
            if not isinstance(e, asyncio.CancelledError):

                def create_error_event_data(exception: Exception) -> str:
                    error_evt = event_handler.error_event(correlation_id, exception)
                    return event_handler.serialize(error_evt)

                event_data = await asyncio.to_thread(create_error_event_data, e)
                await self.stream_service.push_event(
                    correlation_id=correlation_id,
                    event_data=event_data,
                )
                await self.stream_service.update_stream_status(
                    correlation_id,
                    StreamStatus.ERROR,
                    error_message=str(e),
                )
            raise

    async def _handle_cancellation(
        self,
        correlation_id: str,
        event_generator: AsyncGenerator[BaseModel, None],
    ) -> None:
        """Handle cancellation of the stream generator."""
        try:
            cancel = getattr(event_generator, "cancel", None)
            if callable(cancel):
                result = cancel()
                if inspect.isawaitable(result):
                    await result
            else:
                await event_generator.aclose()
        except Exception:
            pass

    async def start_stream_processing(
        self,
        correlation_id: str,
        stream_type: str,
        event_generator: AsyncGenerator[BaseModel, None],
        event_handler: EventHandler,
        metadata: dict[str, Any] | None = None,
        mark_completed: bool = True,
    ) -> asyncio.Task[Any]:
        """Start processing a stream in the background."""
        task: asyncio.Task[Any] = await self.task_manager.create_task(
            correlation_id=correlation_id,
            coro=self.process_stream(
                correlation_id=correlation_id,
                stream_type=stream_type,
                event_generator=event_generator,
                event_handler=event_handler,
                metadata=metadata,
                mark_completed=mark_completed,
            ),
            name=f"stream_processor_{correlation_id}",
        )
        return task

    async def cancel_stream_processing(self, correlation_id: str) -> bool:
        """Cancel stream processing."""
        stream = await self.stream_service.get_stream_metadata(correlation_id)
        if stream is None or stream.status in (
            StreamStatus.COMPLETED,
            StreamStatus.CANCELLED,
            StreamStatus.ERROR,
            StreamStatus.FAILED,
        ):
            return False
        # Readers and the local relay use the public handle. The scheduled
        # work can belong to a separate execution, even on another replica.
        success = await self.task_manager.cancel(
            correlation_id, execution_id=stream.metadata.get("_execution_id")
        )
        if success:
            await self.stream_service.update_stream_status(
                correlation_id,
                StreamStatus.CANCELLED,
            )
        return success
