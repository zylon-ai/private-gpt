import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from celery.exceptions import TaskRevokedError
from celery.exceptions import TimeoutError as CeleryTimeoutError

from private_gpt.celery.result import wait_for_celery_result
from private_gpt.components.chat.models.chat_config_models import ToolSpec
from private_gpt.components.tools.remote_execution import ToolExecutionRequest
from private_gpt.components.tools.tool_execution_outcome import ToolExecutionFailure
from private_gpt.components.tools.tool_scheduler import (
    TOOL_TASK_NAME,
    CeleryToolScheduler,
    LocalToolScheduler,
)
from private_gpt.events.models import TextBlock


def tool_request() -> ToolExecutionRequest:
    return ToolExecutionRequest.model_validate(
        {
            "tool_id": "tool-1",
            "tool_name": "bash",
            "tool_kwargs": {},
            "tool_spec": ToolSpec(name="bash", runtime="server", input_schema={}),
            "context": {"correlation_id": "msg-1", "messages": []},
        }
    )


@pytest.mark.anyio
async def test_local_tool_scheduler_returns_error_result_on_execution_failure(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    execute_tool_request = AsyncMock(side_effect=RuntimeError("boom"))
    monkeypatch.setattr(
        "private_gpt.components.tools.tool_scheduler.execute_tool_request",
        execute_tool_request,
    )

    with caplog.at_level(
        logging.ERROR,
        logger="private_gpt.components.tools.tool_scheduler",
    ):
        response = await LocalToolScheduler().execute(tool_request())

    assert isinstance(response.outcome, ToolExecutionFailure)
    assert response.outcome.error.message == "boom"
    assert response.tool_message is not None
    assert response.tool_message.additional_kwargs["tool_call_id"] == "tool-1"
    assert "Local tool 'bash' execution failed" in caplog.text
    assert "RuntimeError: boom" in caplog.text


@pytest.mark.anyio
async def test_celery_tool_scheduler_execute_dispatches_and_waits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async_result = MagicMock()
    dispatch_task = MagicMock(return_value=async_result)
    response_data = {
        "tool_name": "bash",
        "tool_id": "tool-1",
        "result_content": [TextBlock(text="worker result").model_dump(mode="json")],
        "is_error": False,
        "tool_message": {
            "role": "tool",
            "content": "worker result",
            "additional_kwargs": {"tool_call_id": "tool-1"},
        },
    }
    to_thread = AsyncMock(return_value=response_data)
    monkeypatch.setattr(
        "private_gpt.components.tools.tool_scheduler.dispatch_task", dispatch_task
    )
    monkeypatch.setattr(
        "private_gpt.components.tools.tool_scheduler.to_thread", to_thread
    )
    scheduler = CeleryToolScheduler(
        settings=SimpleNamespace(
            scheduler=SimpleNamespace(
                tools=SimpleNamespace(
                    celery_queue="tools",
                    callback_timeout_seconds=42,
                )
            )
        ),
    )
    request = tool_request()

    response = await scheduler.execute(request)

    assert response.result_content == [TextBlock(text="worker result")]
    dispatch_task.assert_called_once_with(
        task_name=TOOL_TASK_NAME,
        kwargs={"request_data": request.model_dump(mode="json")},
        queue="tools",
        ignore_result=False,
    )
    to_thread.assert_awaited_once_with(wait_for_celery_result, async_result, 42)


@pytest.mark.anyio
async def test_celery_tool_scheduler_async_execute_ignores_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async_result = MagicMock(id="task-abc")
    dispatch_task = MagicMock(return_value=async_result)
    monkeypatch.setattr(
        "private_gpt.components.tools.tool_scheduler.dispatch_task", dispatch_task
    )
    scheduler = CeleryToolScheduler(
        settings=SimpleNamespace(
            scheduler=SimpleNamespace(
                tools=SimpleNamespace(celery_queue="tools"),
            )
        ),
    )
    request = tool_request()

    task_id = await scheduler.async_execute(request)

    assert task_id == "task-abc"
    dispatch_task.assert_called_once_with(
        task_name=TOOL_TASK_NAME,
        kwargs={"request_data": request.model_dump(mode="json")},
        queue="tools",
        task_id="msg-1:tool-1",
        ignore_result=True,
    )


@pytest.mark.anyio
async def test_celery_tool_scheduler_cancel_revokes_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    celery_app = MagicMock()
    monkeypatch.setattr("private_gpt.celery.celery.celery_app", celery_app)

    scheduler = CeleryToolScheduler(
        settings=SimpleNamespace(
            scheduler=SimpleNamespace(tools=SimpleNamespace(celery_queue="tools"))
        ),
    )

    cancelled = await scheduler.cancel(tool_request(), task_id="task-abc")

    assert cancelled is True
    async with asyncio.timeout(2):
        while not celery_app.control.revoke.called:
            await asyncio.sleep(0.01)
    celery_app.control.revoke.assert_called_once_with("task-abc", terminate=True)


def _celery_scheduler() -> CeleryToolScheduler:
    return CeleryToolScheduler(
        settings=SimpleNamespace(
            scheduler=SimpleNamespace(
                tools=SimpleNamespace(celery_queue="tools", callback_timeout_seconds=42)
            )
        ),
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("wait_outcome", "message"),
    [
        # The worker's task failed (state FAILURE): its exception is raised.
        (RuntimeError("worker lost"), "worker lost"),
        # The wait reached callback_timeout_seconds.
        (CeleryTimeoutError("Task task-1 timed out"), "Task task-1 timed out"),
    ],
)
async def test_celery_tool_scheduler_execute_returns_error_result_on_remote_failure(
    monkeypatch: pytest.MonkeyPatch,
    wait_outcome: Exception,
    message: str,
) -> None:
    # As in local mode, a failed execution is an error result, never an
    # exception that the HTTP layer turns into a 4xx or 5xx by its type.
    async_result = MagicMock(id="task-1")
    monkeypatch.setattr(
        "private_gpt.components.tools.tool_scheduler.dispatch_task",
        MagicMock(return_value=async_result),
    )
    monkeypatch.setattr(
        "private_gpt.components.tools.tool_scheduler.to_thread",
        AsyncMock(side_effect=wait_outcome),
    )
    scheduler = _celery_scheduler()
    scheduler.cancel_task = AsyncMock(return_value=True)  # type: ignore[method-assign]

    response = await scheduler.execute(tool_request())

    assert isinstance(response.outcome, ToolExecutionFailure)
    assert response.outcome.error.message == message


@pytest.mark.anyio
async def test_celery_tool_scheduler_execute_returns_error_result_when_revoked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A revoked task is not "failed": its result is the TaskRevokedError itself.
    monkeypatch.setattr(
        "private_gpt.components.tools.tool_scheduler.dispatch_task",
        MagicMock(return_value=MagicMock(id="task-1")),
    )
    monkeypatch.setattr(
        "private_gpt.components.tools.tool_scheduler.to_thread",
        AsyncMock(return_value=TaskRevokedError("revoked")),
    )

    response = await _celery_scheduler().execute(tool_request())

    assert isinstance(response.outcome, ToolExecutionFailure)
    assert response.outcome.error.message == "revoked"
