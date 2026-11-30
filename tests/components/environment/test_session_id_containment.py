"""A session id never names a directory outside the session root.

The session id comes from the chat request (``container``, else
``metadata.user_id``) and the mounters append it to
``{sessions_root}/{layout dir}/``. An id such as ``../..`` must be refused
before any directory is created or mounted.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from private_gpt.components.environment import distributed as _dist
from private_gpt.components.environment.manager import EnvironmentManager
from private_gpt.components.environment.mounter import LocalDirMounter
from private_gpt.components.filesystems.path_resolver import InvalidPathError
from private_gpt.components.sandbox.mount import Mount

_TRAVERSING_IDS = ["../..", "..", "a/b", "../outside", "/etc", "a/../../b"]
_VALID_IDS = [
    "6f1c2f0e-8a57-4a52-9d0c-0d6f3b0e7a11",
    "v1.2",
    "..hidden",
    "a..b",
    "sesión-ñ",
    "user@example.com",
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
    """The session root, two levels deep so ``../..`` stays inside tmp_path."""
    base = tmp_path / "data" / "sessions"
    base.mkdir(parents=True)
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


@pytest.mark.parametrize("session_id", _TRAVERSING_IDS)
def test_local_mounter_refuses_a_traversing_session_id(
    base: Path, tmp_path: Path, session_id: str
) -> None:
    mounter = LocalDirMounter(base)
    before = _tree(tmp_path)

    with pytest.raises(InvalidPathError) as excinfo:
        mounter.session_volumes(session_id)

    assert str(excinfo.value) == _invalid_scope_message(session_id)
    assert _tree(tmp_path) == before


@pytest.mark.parametrize("session_id", _TRAVERSING_IDS)
def test_local_mounter_paths_refuse_a_traversing_session_id(
    base: Path, session_id: str
) -> None:
    mounter = LocalDirMounter(base)

    with pytest.raises(InvalidPathError):
        mounter.uploads_path(session_id)
    with pytest.raises(InvalidPathError):
        mounter.outputs_path(session_id)


@pytest.mark.parametrize("session_id", _VALID_IDS)
def test_local_mounter_keeps_a_session_inside_its_root(
    base: Path, session_id: str
) -> None:
    mounter = LocalDirMounter(base)

    volumes = mounter.session_volumes(session_id)

    assert volumes is not None
    assert [v.host_path for v in volumes] == [
        base / "user" / session_id,
        base / "uploads" / session_id,
        base / "outputs" / session_id,
    ]
    assert all(v.host_path is not None and v.host_path.is_dir() for v in volumes)
    assert mounter.uploads_path(session_id) == base / "uploads" / session_id
    assert mounter.outputs_path(session_id) == base / "outputs" / session_id


@pytest.mark.parametrize("session_id", _TRAVERSING_IDS)
async def test_manager_refuses_a_traversing_session_id_before_any_mounter(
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
async def test_manager_still_creates_a_valid_session(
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
