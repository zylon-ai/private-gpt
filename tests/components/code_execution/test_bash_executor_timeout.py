"""The local executor's default time limit and the sentence it answers.

With no timeout given the executor waited its own literal 60 seconds,
whatever ``code_execution.timeout`` ("Default code execution timeout in
seconds") said, and then answered ``Command timed out after Nones.``: the
sentence printed the request's value, not the seconds waited.

The local sandbox provider now hands the executor ``code_execution.timeout``
as its default, and the sentence names the seconds waited: a whole number
without a decimal point (``60s``), any other as Python writes the float
(``0.5s``).
"""

import asyncio
from pathlib import Path

import pytest

from private_gpt.components.code_execution import bash_executor
from private_gpt.components.code_execution.bash_executor import LocalBashExecutor
from private_gpt.components.sandbox.base import SandboxExecOptions
from private_gpt.components.sandbox.local import LocalSandboxProvider
from private_gpt.settings.settings import settings as _load_settings

# Longer than any limit below, far shorter than the old literal 60 seconds.
_GUARD_SECONDS = 20


def _settings(tmp_path: Path, timeout: int):
    settings = _load_settings().model_copy(deep=True)
    settings.code_execution.provider = "local"
    settings.filesystems.namespaces = {}
    settings.code_execution.workspace_path = str(tmp_path / "workspaces")
    settings.code_execution.timeout = timeout
    return settings


@pytest.fixture
def waited(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Make every wait time out at once, recording the seconds asked."""
    asked: list[float] = []

    async def _wait_for(awaitable, timeout):
        asked.append(timeout)
        awaitable.close()
        raise TimeoutError

    monkeypatch.setattr(bash_executor.asyncio, "wait_for", _wait_for)
    return asked


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [None, 0])
async def test_no_timeout_waits_the_executors_default_and_says_so(
    tmp_path: Path, waited: list[float], timeout: int | None
) -> None:
    result = await LocalBashExecutor().run("sleep 30", tmp_path, timeout=timeout)

    assert waited == [60.0]
    assert result.exit_code == 124
    assert result.success is False
    assert result.stdout == ""
    assert result.stderr == "Command timed out after 60s."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("timeout", "seconds", "sentence"),
    [
        (5, 5.0, "Command timed out after 5s."),
        (120, 120.0, "Command timed out after 120s."),
        (0.5, 0.5, "Command timed out after 0.5s."),
    ],
)
async def test_a_given_timeout_is_waited_and_named(
    tmp_path: Path, waited: list[float], timeout: float, seconds: float, sentence: str
) -> None:
    executor = LocalBashExecutor(default_timeout_seconds=7)

    result = await executor.run("sleep 30", tmp_path, timeout=timeout)  # type: ignore[arg-type]

    assert waited == [seconds]
    assert result.stderr == sentence


@pytest.mark.asyncio
async def test_the_executors_default_is_configurable(
    tmp_path: Path, waited: list[float]
) -> None:
    executor = LocalBashExecutor(default_timeout_seconds=7)

    result = await executor.run("sleep 30", tmp_path)

    assert waited == [7.0]
    assert result.stderr == "Command timed out after 7s."


@pytest.mark.asyncio
async def test_local_sandbox_waits_code_execution_timeout(tmp_path: Path) -> None:
    """A real command, ended at the configured default: nothing is faked."""
    provider = LocalSandboxProvider(_settings(tmp_path, timeout=1))
    session = await provider.create_session()
    try:
        result = await asyncio.wait_for(session.exec("sleep 30"), _GUARD_SECONDS)
    finally:
        await provider.delete_session(session)

    assert result.exit_code == 124
    assert result.stderr == "Command timed out after 1s."
    assert 900 <= result.execution_time_ms < 10_000


@pytest.mark.asyncio
async def test_local_sandbox_request_timeout_wins(tmp_path: Path) -> None:
    provider = LocalSandboxProvider(_settings(tmp_path, timeout=30))
    session = await provider.create_session()
    try:
        result = await asyncio.wait_for(
            session.exec("sleep 30", SandboxExecOptions(timeout=1)), _GUARD_SECONDS
        )
    finally:
        await provider.delete_session(session)

    assert result.exit_code == 124
    assert result.stderr == "Command timed out after 1s."


async def test_cancelled_command_kills_its_process(tmp_path: Path) -> None:
    # Cancelling the caller (a client disconnect) must stop the work, not
    # only the wait: the command runs in its own session (setsid).
    import os

    pid_file = tmp_path / "pid"
    run = asyncio.create_task(
        LocalBashExecutor().run(f"echo $$ > {pid_file}; exec sleep 30", tmp_path)
    )
    for _ in range(100):
        if pid_file.exists() and pid_file.read_text().strip():
            break
        await asyncio.sleep(0.05)
    pid = int(pid_file.read_text())

    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        await asyncio.sleep(0.05)
    pytest.fail(f"process {pid} still running after the cancellation")
