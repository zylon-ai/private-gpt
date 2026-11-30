"""LocalObjectStorage never touches a file outside its root."""

from pathlib import Path

import pytest

from private_gpt.components.filesystems.path_resolver import PathEscapeError
from private_gpt.components.storage.models import StoredFile
from private_gpt.components.storage.object_storage import LocalObjectStorage

_MARKER_CONTENT = b"outside-marker\n"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "store"
    (root / "uploads" / "scope").mkdir(parents=True)
    return root


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "marker.txt").write_bytes(_MARKER_CONTENT)
    return outside


@pytest.fixture
def storage(root: Path) -> LocalObjectStorage:
    return LocalObjectStorage(root_path=str(root))


def _escapes(outside: Path) -> list[tuple[str, str]]:
    """(prefix, path) pairs whose target is ``outside/marker.txt``."""
    return [
        ("uploads/../../outside", "marker.txt"),
        ("uploads/scope", "../../../outside/marker.txt"),
        ("uploads/scope", str(outside / "marker.txt")),
        (str(outside), "marker.txt"),
    ]


async def test_read_and_stat_refuse_a_target_outside_the_root(
    storage: LocalObjectStorage, outside: Path
) -> None:
    for prefix, path in _escapes(outside):
        with pytest.raises(PathEscapeError):
            await storage.read_file(prefix, path)
        with pytest.raises(PathEscapeError):
            await storage.stat_file(prefix, path)


async def test_write_refuses_a_target_outside_the_root(
    storage: LocalObjectStorage, outside: Path
) -> None:
    for prefix, path in _escapes(outside):
        with pytest.raises(PathEscapeError):
            await storage.write_file(prefix, path, b"overwritten")
        with pytest.raises(PathEscapeError):
            await storage.write_bundle(
                prefix, [StoredFile(path=path, content=b"overwritten")]
            )
    assert (outside / "marker.txt").read_bytes() == _MARKER_CONTENT
    assert sorted(p.name for p in outside.iterdir()) == ["marker.txt"]


async def test_delete_refuses_a_target_outside_the_root(
    storage: LocalObjectStorage, outside: Path
) -> None:
    for prefix, path in _escapes(outside):
        with pytest.raises(PathEscapeError):
            await storage.delete_file(prefix, path)
    for prefix in ("uploads/../../outside", "..", str(outside)):
        with pytest.raises(PathEscapeError):
            await storage.delete_prefix(prefix)
    assert (outside / "marker.txt").read_bytes() == _MARKER_CONTENT


async def test_list_refuses_a_prefix_outside_the_root(
    storage: LocalObjectStorage, outside: Path
) -> None:
    for prefix in ("uploads/../../outside", "..", str(outside)):
        with pytest.raises(PathEscapeError):
            await storage.list_files(prefix)
        with pytest.raises(PathEscapeError):
            await storage.list_files_meta(prefix)


async def test_symlink_leaving_the_root_is_refused(
    storage: LocalObjectStorage, root: Path, outside: Path
) -> None:
    (root / "uploads" / "scope" / "link.txt").symlink_to(outside / "marker.txt")
    with pytest.raises(PathEscapeError):
        await storage.read_file("uploads/scope", "link.txt")
    with pytest.raises(PathEscapeError):
        await storage.write_file("uploads/scope", "link.txt", b"overwritten")
    assert (outside / "marker.txt").read_bytes() == _MARKER_CONTENT


async def test_keys_inside_the_root_still_work(
    storage: LocalObjectStorage, root: Path
) -> None:
    for prefix, path in (
        ("uploads/scope", "data.csv"),
        ("uploads/scope", "data/2024/report.csv"),
        ("uploads/scope", "x//./y.txt"),
        ("uploads/v1.2", "a.txt"),
        ("uploads/sesión-ñ", "ñ.txt"),
        ("uploads/", "no-scope.txt"),
        ("", "top.txt"),
    ):
        await storage.write_file(prefix, path, b"content")
        assert await storage.read_file(prefix, path) == b"content"
        info = await storage.stat_file(prefix, path)
        assert info is not None
        assert info.path == path
        assert await storage.delete_file(prefix, path) is True
        assert await storage.stat_file(prefix, path) is None

    await storage.write_bundle(
        "bundles/one", [StoredFile(path="dir/a.txt", content=b"a")]
    )
    assert await storage.list_files("bundles/one") == ["dir/a.txt"]
    assert [f.path for f in await storage.list_files_meta("bundles/one")] == [
        "dir/a.txt"
    ]
    await storage.delete_prefix("bundles/one")
    assert not (root / "bundles" / "one").exists()
    assert await storage.list_files("missing") == []


async def test_root_reached_through_a_symlink_still_works(
    tmp_path: Path, root: Path
) -> None:
    link = tmp_path / "store-link"
    link.symlink_to(root, target_is_directory=True)
    storage = LocalObjectStorage(root_path=str(link))
    await storage.write_file("uploads/scope", "a.txt", b"content")
    assert await storage.read_file("uploads/scope", "a.txt") == b"content"
