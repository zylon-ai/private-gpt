"""A relative sessions root still gives a sandbox paths its commands can use.

The shipped ``filesystems.namespaces.session.root`` is relative
(``local_data/private_gpt/volumes/sessions``). The local mounter joined the
session's folders to it as written, so the local sandbox rewrote a canonical
path in a command (``/mnt/user-data/uploads/a.txt``) to a relative host path,
while the command itself runs in the session's workspace folder: every
command naming a canonical path answered ``No such file or directory``. The
mounter's folders are absolute, whatever the root is written as.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from private_gpt.components.code_execution.bash_executor import LocalBashExecutor
from private_gpt.components.environment.mounter import LocalDirMounter
from private_gpt.components.sandbox.local import BashExecutorSandbox

_RELATIVE_ROOT = Path("local_data/private_gpt/volumes/sessions")


@pytest.fixture
def working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The server's working directory, which a relative root is read from."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _executor() -> LocalBashExecutor:
    # Limits far above what `cat` and `echo` need, so none of them decides
    # the outcome on any machine.
    return LocalBashExecutor(
        cpu_limit_seconds=30,
        memory_limit_mb=4096,
        fsize_limit_mb=50,
        nproc_limit=100_000,
        output_cap_bytes=1_048_576,
    )


def test_the_mounters_folders_are_absolute(working_directory: Path) -> None:
    volumes = LocalDirMounter(_RELATIVE_ROOT).session_volumes("sess1")

    assert volumes is not None
    for volume in volumes:
        assert volume.host_path is not None
        assert volume.host_path.is_absolute()
        assert volume.host_path.is_dir()
    assert (working_directory / _RELATIVE_ROOT / "uploads" / "sess1").is_dir()


async def test_a_command_reads_and_writes_canonical_paths_on_a_relative_root(
    working_directory: Path,
) -> None:
    mounter = LocalDirMounter(_RELATIVE_ROOT)
    volumes = mounter.session_volumes("sess1")
    assert volumes is not None
    upload = working_directory / _RELATIVE_ROOT / "uploads" / "sess1" / "a.txt"
    upload.write_bytes(b"uploaded\n")
    sandbox = BashExecutorSandbox(volumes, _executor())

    read = await sandbox.exec("cat /mnt/user-data/uploads/a.txt")
    assert (read.exit_code, read.stdout, read.stderr) == (0, "uploaded\n", "")

    written = await sandbox.exec("echo hi > /mnt/user-data/outputs/o.txt")
    assert (written.exit_code, written.stderr) == (0, "")
    output = working_directory / _RELATIVE_ROOT / "outputs" / "sess1" / "o.txt"
    assert output.read_bytes() == b"hi\n"

    where = await sandbox.exec("pwd")
    assert where.stdout == "/home/agent/workspace\n"
