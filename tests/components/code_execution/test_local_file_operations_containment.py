"""The local sandbox's file operations stay inside the mount a path names.

A sandbox path was joined to its mount's host folder as it was, so
``/home/agent/workspace/../../outside.txt`` wrote beside the session's
folder, and ``/mnt/user-data/outputs/../uploads/x`` wrote into the
read-only uploads past the text-only read-only check. A rest after a
folder mount's target that has a ``..`` part or begins with ``/`` (which
replaces the folder altogether) is refused, as a path of no mount is.
"""

from pathlib import Path

import pytest

from private_gpt.components.code_execution.bash_executor import LocalBashExecutor
from private_gpt.components.sandbox.local import BashExecutorSandbox
from private_gpt.components.sandbox.mount import Mount


def _sandbox(tmp_path: Path) -> BashExecutorSandbox:
    for area in ("user", "uploads", "outputs"):
        (tmp_path / "sessions" / area / "s1").mkdir(parents=True)
    mounts = [
        Mount(
            target="/home/agent/workspace/",
            access="rw",
            host_path=tmp_path / "sessions" / "user" / "s1",
        ),
        Mount(
            target="/mnt/user-data/uploads/",
            access="ro",
            host_path=tmp_path / "sessions" / "uploads" / "s1",
        ),
        Mount(
            target="/mnt/user-data/outputs/",
            access="rw",
            host_path=tmp_path / "sessions" / "outputs" / "s1",
        ),
    ]
    return BashExecutorSandbox(mounts, LocalBashExecutor())


@pytest.mark.parametrize(
    "path",
    [
        "/home/agent/workspace/../../outside.txt",
        "/home/agent/workspace/a/../../../../outside.txt",
        "/mnt/user-data/outputs/../uploads/planted.txt",
        "/home/agent/workspace//tmp/outside.txt",
    ],
)
async def test_a_write_cannot_leave_its_mount(tmp_path: Path, path: str) -> None:
    sandbox = _sandbox(tmp_path)
    before = sorted(p for p in tmp_path.rglob("*"))

    with pytest.raises(ValueError, match="session mount"):
        await sandbox.write_file(path, b"x")

    assert sorted(p for p in tmp_path.rglob("*")) == before


async def test_a_read_cannot_leave_its_mount(tmp_path: Path) -> None:
    sandbox = _sandbox(tmp_path)
    (tmp_path / "sessions" / "user" / "secret.txt").write_bytes(b"other session")

    with pytest.raises(ValueError, match="session mount"):
        await sandbox.read_file("/home/agent/workspace/../secret.txt")


async def test_paths_inside_a_mount_still_work(tmp_path: Path) -> None:
    sandbox = _sandbox(tmp_path)

    await sandbox.write_file("/home/agent/workspace/a/b.txt", b"ok")
    await sandbox.write_file("/mnt/user-data/outputs/a..b.txt", b"ok")

    assert await sandbox.read_file("/home/agent/workspace/a/./b.txt") == b"ok"
    assert (tmp_path / "sessions" / "outputs" / "s1" / "a..b.txt").read_bytes() == b"ok"
