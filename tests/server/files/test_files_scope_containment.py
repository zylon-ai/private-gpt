"""A session scope or file ID never reaches a file outside the storage root.

The session layout builds its storage prefix from the ``scope_id`` query
value and its key from the decoded file ID. Both come from the client, so a
scope such as ``../../outside`` or an ID decoding to an absolute path must
not read, list, write or delete anything outside the configured root.
"""

import io
from pathlib import Path
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from private_gpt.server.files.file_models import FileListResponse, FileMetadata
from private_gpt.server.files.file_service import _decode_file_id, _encode_file_id
from tests.server.files.conftest import (
    _FILE_CONTENT,
    _FILE_NAME,
    _MIME_TYPE,
    _SESSION_ID,
)

_MARKER_CONTENT = b"outside-marker\n"
_MARKER_ID = _encode_file_id("/mnt/user-data/uploads/marker.txt")


@pytest.fixture
def outside_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A sibling of the storage root holding one file the API must not reach."""
    outside = tmp_path_factory.mktemp("outside")
    (outside / "marker.txt").write_bytes(_MARKER_CONTENT)
    return outside


@pytest.fixture
def traversing_scope(volume_root: Path, outside_dir: Path) -> str:
    """A scope that walks from ``{root}/uploads/`` to *outside_dir*."""
    assert outside_dir.parent == volume_root.parent
    return f"../../{outside_dir.name}"


def _invalid_scope_detail(scope: str) -> str:
    # The same answer the directory namespaces give through PathResolver.
    return f"scope must be a single path segment without '..' or '/': {scope!r}"


def _scope_query(scope: str) -> str:
    return f"scope_id={quote(scope, safe='')}"


def test_traversing_scope_cannot_read_metadata(
    files_client: TestClient, traversing_scope: str
) -> None:
    resp = files_client.get(f"/v1/files/{_MARKER_ID}?{_scope_query(traversing_scope)}")
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == _invalid_scope_detail(traversing_scope)


def test_traversing_scope_cannot_head(
    files_client: TestClient, traversing_scope: str
) -> None:
    resp = files_client.request(
        "HEAD", f"/v1/files/{_MARKER_ID}?{_scope_query(traversing_scope)}"
    )
    assert resp.status_code == 400


def test_traversing_scope_cannot_read_content(
    files_client: TestClient, traversing_scope: str
) -> None:
    resp = files_client.get(
        f"/v1/files/{_MARKER_ID}/content?{_scope_query(traversing_scope)}"
    )
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == _invalid_scope_detail(traversing_scope)
    assert _MARKER_CONTENT not in resp.content


def test_traversing_scope_cannot_list(
    files_client: TestClient, traversing_scope: str
) -> None:
    resp = files_client.get(f"/v1/files?{_scope_query(traversing_scope)}")
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == _invalid_scope_detail(traversing_scope)


def test_traversing_scope_cannot_upload(
    files_client: TestClient, traversing_scope: str, outside_dir: Path
) -> None:
    resp = files_client.post(
        f"/v1/files?{_scope_query(traversing_scope)}",
        files={"file": (_FILE_NAME, io.BytesIO(_FILE_CONTENT), _MIME_TYPE)},
    )
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == _invalid_scope_detail(traversing_scope)
    assert not (outside_dir / _FILE_NAME).exists()


def test_traversing_scope_cannot_put(
    files_client: TestClient, traversing_scope: str, outside_dir: Path
) -> None:
    for key, written in (
        ("put.txt", "put.txt"),
        ("outputs/put.txt", "put.txt"),
        ("workspace/put.txt", "put.txt"),
    ):
        resp = files_client.put(
            f"/v1/files/{key}?{_scope_query(traversing_scope)}",
            content=_FILE_CONTENT,
        )
        assert resp.status_code == 400, (key, resp.text)
        assert resp.json()["detail"] == _invalid_scope_detail(traversing_scope)
        assert not (outside_dir / written).exists()
    assert sorted(p.name for p in outside_dir.iterdir()) == ["marker.txt"]


def test_traversing_scope_cannot_delete(
    files_client: TestClient, traversing_scope: str, outside_dir: Path
) -> None:
    resp = files_client.delete(
        f"/v1/files/{_MARKER_ID}?{_scope_query(traversing_scope)}"
    )
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == _invalid_scope_detail(traversing_scope)
    assert (outside_dir / "marker.txt").read_bytes() == _MARKER_CONTENT


def test_traversing_scope_cannot_delete_by_prefix(
    files_client: TestClient, traversing_scope: str, outside_dir: Path
) -> None:
    resp = files_client.delete(
        f"/v1/files?{_scope_query(traversing_scope)}&prefix=marker"
    )
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == _invalid_scope_detail(traversing_scope)
    assert (outside_dir / "marker.txt").read_bytes() == _MARKER_CONTENT


@pytest.mark.parametrize("scope", ["..", "a/b", "/abs", "a/../b"])
def test_scope_must_be_a_single_segment(files_client: TestClient, scope: str) -> None:
    resp = files_client.get(f"/v1/files?{_scope_query(scope)}")
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == _invalid_scope_detail(scope)


def _absolute_ids(target: Path) -> list[tuple[str, str]]:
    """(scope, file ID) pairs that used to resolve to the absolute *target*."""
    parts = target.resolve().parts
    return [
        # A key that is absolute below a layout folder.
        (_SESSION_ID, _encode_file_id(f"/mnt/user-data/uploads/{target.resolve()}")),
        # A path outside the layout: its first segment taken as the scope.
        (parts[1], _encode_file_id("/" + "/".join(parts[2:]))),
    ]


def test_absolute_file_id_is_not_found(
    files_client: TestClient, outside_dir: Path
) -> None:
    marker = outside_dir / "marker.txt"
    for scope, file_id in _absolute_ids(marker):
        url = f"/v1/files/{file_id}"
        query = _scope_query(scope)

        meta = files_client.get(f"{url}?{query}")
        assert meta.status_code == 404, (scope, meta.text)
        assert meta.json()["detail"] == f"File '{file_id}' not found."

        head = files_client.request("HEAD", f"{url}?{query}")
        assert head.status_code == 404, scope

        content = files_client.get(f"{url}/content?{query}")
        assert content.status_code == 404, (scope, content.text)
        assert content.json()["detail"] == f"File '{file_id}' not found."

        deleted = files_client.delete(f"{url}?{query}")
        assert deleted.status_code == 404, (scope, deleted.text)
        assert deleted.json()["detail"] == f"File '{file_id}' not found."
        assert marker.read_bytes() == _MARKER_CONTENT


@pytest.mark.parametrize("scope", ["v1.2", ".hidden", "sesión-ñ", "a b", ""])
def test_ordinary_scopes_still_work(
    files_client: TestClient, volume_root: Path, scope: str
) -> None:
    query = _scope_query(scope)
    upload = files_client.post(
        f"/v1/files?{query}&path=data/2024/report.csv",
        files={"file": (_FILE_NAME, io.BytesIO(_FILE_CONTENT), _MIME_TYPE)},
    )
    assert upload.status_code == 200, upload.text
    meta = FileMetadata.model_validate(upload.json())
    assert meta.scope.id == scope
    stored = volume_root / "uploads" / scope / "data" / "2024" / "report.csv"
    assert stored.read_bytes() == _FILE_CONTENT

    content = files_client.get(f"/v1/files/{meta.id}/content?{query}")
    assert content.status_code == 200, content.text
    assert content.content == _FILE_CONTENT

    listing = files_client.get(f"/v1/files?{query}")
    assert listing.status_code == 200, listing.text
    ids = [f.id for f in FileListResponse.model_validate(listing.json()).data]
    assert meta.id in ids

    deleted = files_client.delete(f"/v1/files/{meta.id}?{query}")
    assert deleted.status_code == 200, deleted.text
    assert not stored.exists()


def test_key_with_empty_and_dot_segments_still_works(
    files_client: TestClient, volume_root: Path
) -> None:
    key = "x//./y.txt"
    upload = files_client.post(
        f"/v1/files?scope_id={_SESSION_ID}&path={quote(key, safe='')}",
        files={"file": (_FILE_NAME, io.BytesIO(_FILE_CONTENT), _MIME_TYPE)},
    )
    assert upload.status_code == 200, upload.text
    meta = FileMetadata.model_validate(upload.json())
    assert _decode_file_id(meta.id) == f"/mnt/user-data/uploads/{key}"
    stored = volume_root / "uploads" / _SESSION_ID / "x" / "y.txt"
    assert stored.read_bytes() == _FILE_CONTENT

    content = files_client.get(
        f"/v1/files/{meta.id}/content?scope_id={_SESSION_ID}",
    )
    assert content.status_code == 200, content.text
    assert content.content == _FILE_CONTENT
