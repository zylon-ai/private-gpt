"""An empty session id or ``.`` never names the folder of every session.

The mounters append the session id to ``{sessions_root}/{layout dir}/``. An
empty id or ``.`` names ``{sessions_root}/{layout dir}`` itself, the folder
that holds every session's files: mounted into a sandbox, it would hand one
session the files of all. Both are refused before any directory is created
or mounted, as an id with ``..`` or ``/`` is.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from private_gpt.components.environment import distributed as _dist
from private_gpt.components.environment.manager import EnvironmentManager
from private_gpt.components.environment.mounter import LocalDirMounter
from private_gpt.components.filesystems.path_resolver import InvalidPathError
from private_gpt.components.sandbox.mount import Mount

_EVERY_SESSION_IDS = ["", "."]
_VALID_IDS = [
    "6f1c2f0e-8a57-4a52-9d0c-0d6f3b0e7a11",
    "v1.2",
    ".hidden",
    "...",
    "a b",
    " ",
    "sesión-ñ",
]


@pytest.fixture(autouse=True)
def _clean_distributed_state() -> None:
    """Isolate the process-wide fallback coordination state per test."""
    _dist._fallback_locks.clear()
    _dist._fallback_activity.clear()
    yield
    _dist._fallback_locks.clear()
    _dist._fallback_activity.clear()


@pytest.fixture
def base(tmp_path: Path) -> Path:
    """The sessions root, with another session's upload already in it."""
    base = tmp_path / "data" / "sessions"
    other = base / "uploads" / "other-session"
    other.mkdir(parents=True)
    (other / "secret.txt").write_bytes(b"another session's secret\n")
    return base


def _tree(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def _invalid_scope_message(session_id: str) -> str:
    # The same answer the Files API gives for the scope the id doubles as.
    return f"scope must be a single path segment without '..' or '/': {session_id!r}"


class _RecordingMounter(LocalDirMounter):
    """Stands for any mounter (the enterprise one joins the id the same way)."""

    def __init__(self, base: Path) -> None:
        super().__init__(base)
        self.asked: list[str] = []

    def session_volumes(self, session_id: str) -> list[Mount] | None:
        self.asked.append(session_id)
        return super().session_volumes(session_id)


class _Sandbox:
    sandbox_id = "sandbox-1"

    async def make_dir(self, canonical: str, **kwargs) -> None:
        pass

    async def remove_mount(self, canonical: str) -> None:
        pass


class _Provider:
    def __init__(self) -> None:
        self.created: list[str | None] = []

    async def restore_session(
        self, session_id, timeout=None, bundle_specs=None, *, fingerprint=None
    ):
        return None

    async def create_session(
        self,
        user_id=None,
        timeout=None,
        bundle_specs=None,
        *,
        session_id=None,
        volumes=None,
        env=None,
        fingerprint=None,
    ) -> _Sandbox:
        self.created.append(session_id)
        return _Sandbox()


@pytest.mark.parametrize("session_id", _EVERY_SESSION_IDS)
def test_local_mounter_refuses_the_folder_of_every_session(
    base: Path, tmp_path: Path, session_id: str
) -> None:
    mounter = LocalDirMounter(base)
    before = _tree(tmp_path)

    with pytest.raises(InvalidPathError) as excinfo:
        mounter.session_volumes(session_id)
    assert str(excinfo.value) == _invalid_scope_message(session_id)

    with pytest.raises(InvalidPathError):
        mounter.uploads_path(session_id)
    with pytest.raises(InvalidPathError):
        mounter.outputs_path(session_id)

    assert _tree(tmp_path) == before


@pytest.mark.parametrize("session_id", _EVERY_SESSION_IDS)
async def test_manager_refuses_the_folder_of_every_session_before_any_mounter(
    base: Path, tmp_path: Path, session_id: str
) -> None:
    mounter = _RecordingMounter(base)
    provider = _Provider()
    manager = EnvironmentManager(
        sandbox_provider=provider, layout_mounter=mounter, ttl_seconds=3600
    )
    before = _tree(tmp_path)

    with pytest.raises(InvalidPathError) as excinfo:
        await manager.acquire(session_id)

    assert str(excinfo.value) == _invalid_scope_message(session_id)
    assert mounter.asked == []
    assert provider.created == []
    assert _tree(tmp_path) == before


@pytest.mark.parametrize("session_id", _VALID_IDS)
async def test_a_one_segment_session_id_still_gets_its_own_folders(
    base: Path, session_id: str
) -> None:
    mounter = _RecordingMounter(base)
    provider = _Provider()
    manager = EnvironmentManager(
        sandbox_provider=provider, layout_mounter=mounter, ttl_seconds=3600
    )

    await manager.acquire(session_id)

    assert mounter.asked == [session_id]
    assert provider.created == [session_id]
    assert (base / "user" / session_id).is_dir()
    assert mounter.uploads_path(session_id) == base / "uploads" / session_id
    assert mounter.outputs_path(session_id) == base / "outputs" / session_id
    assert mounter.uploads_path(session_id) != base / "uploads"
