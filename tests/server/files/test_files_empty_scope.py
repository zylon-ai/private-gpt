"""An empty scope or ``.`` never names the folder that holds every scope.

A scope is joined into a path: ``uploads/{scope_id}`` in the session layout,
``{root}/{scope_id}/{path}`` in a directory namespace. With an empty scope or
``.`` that path is the folder holding every scope, so a caller that knows no
scope id at all could list every scope's files and read, replace or delete
them. Both are refused, in both layouts, before anything is touched.
"""

import io
from pathlib import Path
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from private_gpt.server.files.file_models import FileListResponse, FileMetadata
from private_gpt.server.files.file_service import _encode_file_id
from tests.server.files.conftest import _FILE_CONTENT, _FILE_NAME, _MIME_TYPE

_OTHER_SCOPE = "6f1c2f0e-8a57-4a52-9d0c-0d6f3b0e7a11"
_SECRET = b"another scope's secret\n"
_NAMESPACE = "artifacts"

_EVERY_SCOPE = ["", "."]
_VALID_SCOPES = [
    "6f1c2f0e-8a57-4a52-9d0c-0d6f3b0e7a12",
    "v1.2",
    ".hidden",
    "...",
    "a b",
    " ",
    "sesión-ñ",
]


def _invalid_scope_detail(scope: str) -> str:
    # The answer a scope with ``..`` or ``/`` gets, in both layouts.
    return f"scope must be a single path segment without '..' or '/': {scope!r}"


def _scope_query(scope: str) -> str:
    return f"scope_id={quote(scope, safe='')}"


def _tree(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def _assert_refused(resp, scope: str) -> None:
    assert resp.status_code == 400, resp.text
    assert resp.json() == {"detail": _invalid_scope_detail(scope)}


# ---------------------------------------------------------------------------
# Session layout: {root}/uploads/{scope}/..., {root}/outputs/{scope}/...
# ---------------------------------------------------------------------------


@pytest.fixture
def other_session(volume_root: Path) -> Path:
    """Another session's upload, which only its own scope may reach."""
    secret = volume_root / "uploads" / _OTHER_SCOPE / "secret.txt"
    secret.parent.mkdir(parents=True)
    secret.write_bytes(_SECRET)
    output = volume_root / "outputs" / _OTHER_SCOPE / "result.txt"
    output.parent.mkdir(parents=True)
    output.write_bytes(_SECRET)
    return secret


# With an empty scope the storage prefix is ``uploads/``: the other session's
# file is the key ``<other scope>/secret.txt`` below it.
_SECRET_ID = _encode_file_id(f"/mnt/user-data/uploads/{_OTHER_SCOPE}/secret.txt")


@pytest.mark.parametrize("scope", _EVERY_SCOPE)
def test_session_list_is_refused(
    files_client: TestClient, other_session: Path, scope: str
) -> None:
    for extra in ("", "&prefix=", f"&prefix={_OTHER_SCOPE}"):
        resp = files_client.get(f"/v1/files?{_scope_query(scope)}{extra}")
        _assert_refused(resp, scope)
        assert _OTHER_SCOPE not in resp.text


@pytest.mark.parametrize("scope", _EVERY_SCOPE)
def test_session_metadata_and_content_are_refused(
    files_client: TestClient, other_session: Path, scope: str
) -> None:
    query = _scope_query(scope)

    meta = files_client.get(f"/v1/files/{_SECRET_ID}?{query}")
    _assert_refused(meta, scope)

    head = files_client.request("HEAD", f"/v1/files/{_SECRET_ID}?{query}")
    assert head.status_code == 400

    content = files_client.get(f"/v1/files/{_SECRET_ID}/content?{query}")
    _assert_refused(content, scope)
    assert _SECRET not in content.content


@pytest.mark.parametrize("scope", _EVERY_SCOPE)
def test_session_delete_is_refused(
    files_client: TestClient, other_session: Path, scope: str
) -> None:
    resp = files_client.delete(f"/v1/files/{_SECRET_ID}?{_scope_query(scope)}")
    _assert_refused(resp, scope)
    assert other_session.read_bytes() == _SECRET


@pytest.mark.parametrize("scope", _EVERY_SCOPE)
def test_session_delete_by_prefix_is_refused(
    files_client: TestClient, other_session: Path, scope: str
) -> None:
    resp = files_client.delete(f"/v1/files?{_scope_query(scope)}&prefix={_OTHER_SCOPE}")
    _assert_refused(resp, scope)
    assert other_session.read_bytes() == _SECRET

    # The empty prefix is still checked before the scope.
    resp = files_client.delete(f"/v1/files?{_scope_query(scope)}&prefix=")
    assert resp.status_code == 400, resp.text
    assert resp.json() == {"detail": "prefix must be non-empty for bulk delete."}


@pytest.mark.parametrize("scope", _EVERY_SCOPE)
def test_session_writes_are_refused(
    files_client: TestClient, volume_root: Path, other_session: Path, scope: str
) -> None:
    before = _tree(volume_root)
    query = _scope_query(scope)

    upload = files_client.post(
        f"/v1/files?{query}&path={_OTHER_SCOPE}/secret.txt",
        files={"file": (_FILE_NAME, io.BytesIO(_FILE_CONTENT), _MIME_TYPE)},
    )
    _assert_refused(upload, scope)

    for key in (
        f"{_OTHER_SCOPE}/secret.txt",
        f"outputs/{_OTHER_SCOPE}/result.txt",
        f"workspace/{_OTHER_SCOPE}/planted.txt",
    ):
        put = files_client.put(f"/v1/files/{key}?{query}", content=_FILE_CONTENT)
        _assert_refused(put, scope)

    assert _tree(volume_root) == before
    assert other_session.read_bytes() == _SECRET


@pytest.mark.parametrize("scope", _VALID_SCOPES)
def test_session_one_segment_scopes_still_work(
    files_client: TestClient, volume_root: Path, other_session: Path, scope: str
) -> None:
    query = _scope_query(scope)
    upload = files_client.post(
        f"/v1/files?{query}&path=data/report.csv",
        files={"file": (_FILE_NAME, io.BytesIO(_FILE_CONTENT), _MIME_TYPE)},
    )
    assert upload.status_code == 200, upload.text
    meta = FileMetadata.model_validate(upload.json())
    assert meta.scope.id == scope
    stored = volume_root / "uploads" / scope / "data" / "report.csv"
    assert stored.read_bytes() == _FILE_CONTENT

    listing = files_client.get(f"/v1/files?{query}")
    assert listing.status_code == 200, listing.text
    ids = [f.id for f in FileListResponse.model_validate(listing.json()).data]
    assert ids == [meta.id]

    content = files_client.get(f"/v1/files/{meta.id}/content?{query}")
    assert content.status_code == 200, content.text
    assert content.content == _FILE_CONTENT

    deleted = files_client.delete(f"/v1/files/{meta.id}?{query}")
    assert deleted.status_code == 200, deleted.text
    assert not stored.exists()
    assert other_session.read_bytes() == _SECRET


# ---------------------------------------------------------------------------
# Directory namespace: {root}/{scope}/{path}
# ---------------------------------------------------------------------------


@pytest.fixture
def other_directory_scope(volume_root: Path) -> Path:
    """Another scope's file in the ``artifacts`` directory namespace."""
    secret = volume_root / "artifacts_ns" / _OTHER_SCOPE / "secret.txt"
    secret.parent.mkdir(parents=True)
    secret.write_bytes(_SECRET)
    return secret


def _ns_query(scope: str) -> str:
    return f"{_scope_query(scope)}&namespace={_NAMESPACE}"


@pytest.mark.parametrize("scope", _EVERY_SCOPE)
def test_directory_list_is_refused(
    files_namespaces_client: TestClient, other_directory_scope: Path, scope: str
) -> None:
    for extra in ("", "&prefix=", f"&prefix={_OTHER_SCOPE}"):
        resp = files_namespaces_client.get(f"/v1/files?{_ns_query(scope)}{extra}")
        _assert_refused(resp, scope)
        assert _OTHER_SCOPE not in resp.text


@pytest.mark.parametrize("scope", _EVERY_SCOPE)
def test_directory_metadata_and_content_are_refused(
    files_namespaces_client: TestClient, other_directory_scope: Path, scope: str
) -> None:
    url = f"/v1/files/{_OTHER_SCOPE}/secret.txt"
    query = _ns_query(scope)

    meta = files_namespaces_client.get(f"{url}?{query}")
    _assert_refused(meta, scope)

    head = files_namespaces_client.request("HEAD", f"{url}?{query}")
    assert head.status_code == 400

    content = files_namespaces_client.get(f"{url}/content?{query}")
    _assert_refused(content, scope)
    assert _SECRET not in content.content


@pytest.mark.parametrize("scope", _EVERY_SCOPE)
def test_directory_deletes_are_refused(
    files_namespaces_client: TestClient, other_directory_scope: Path, scope: str
) -> None:
    query = _ns_query(scope)

    one = files_namespaces_client.delete(f"/v1/files/{_OTHER_SCOPE}/secret.txt?{query}")
    _assert_refused(one, scope)

    by_prefix = files_namespaces_client.delete(
        f"/v1/files?{query}&prefix={_OTHER_SCOPE}"
    )
    _assert_refused(by_prefix, scope)
    assert other_directory_scope.read_bytes() == _SECRET

    # The empty prefix is still checked before the scope.
    resp = files_namespaces_client.delete(f"/v1/files?{query}&prefix=")
    assert resp.status_code == 400, resp.text
    assert resp.json() == {"detail": "prefix must be non-empty for bulk delete."}


@pytest.mark.parametrize("scope", _EVERY_SCOPE)
def test_directory_writes_are_refused(
    files_namespaces_client: TestClient,
    volume_root: Path,
    other_directory_scope: Path,
    scope: str,
) -> None:
    before = _tree(volume_root)
    query = _ns_query(scope)

    put = files_namespaces_client.put(
        f"/v1/files/{_OTHER_SCOPE}/secret.txt?{query}", content=_FILE_CONTENT
    )
    _assert_refused(put, scope)

    upload = files_namespaces_client.post(
        f"/v1/files?{query}&path={_OTHER_SCOPE}/secret.txt",
        files={"file": (_FILE_NAME, io.BytesIO(_FILE_CONTENT), _MIME_TYPE)},
    )
    _assert_refused(upload, scope)

    assert _tree(volume_root) == before
    assert other_directory_scope.read_bytes() == _SECRET


@pytest.mark.parametrize("scope", _EVERY_SCOPE)
def test_unknown_namespace_is_still_answered_first(
    files_namespaces_client: TestClient, scope: str
) -> None:
    refused_scope = files_namespaces_client.get(
        f"/v1/files?{_scope_query('..')}&namespace=nope"
    )
    resp = files_namespaces_client.get(
        f"/v1/files?{_scope_query(scope)}&namespace=nope"
    )
    assert resp.status_code == 400, resp.text
    assert resp.json() == refused_scope.json()
    assert "scope must be" not in resp.text


@pytest.mark.parametrize("scope", _VALID_SCOPES)
def test_directory_one_segment_scopes_still_work(
    files_namespaces_client: TestClient,
    volume_root: Path,
    other_directory_scope: Path,
    scope: str,
) -> None:
    query = _ns_query(scope)
    put = files_namespaces_client.put(
        f"/v1/files/data/report.csv?{query}", content=_FILE_CONTENT
    )
    assert put.status_code == 200, put.text
    stored = volume_root / "artifacts_ns" / scope / "data" / "report.csv"
    assert stored.read_bytes() == _FILE_CONTENT

    listing = files_namespaces_client.get(f"/v1/files?{query}")
    assert listing.status_code == 200, listing.text
    ids = [f.id for f in FileListResponse.model_validate(listing.json()).data]
    assert ids == ["data/report.csv"]

    content = files_namespaces_client.get(f"/v1/files/data/report.csv/content?{query}")
    assert content.status_code == 200, content.text
    assert content.content == _FILE_CONTENT

    deleted = files_namespaces_client.delete(f"/v1/files/data/report.csv?{query}")
    assert deleted.status_code == 200, deleted.text
    assert not stored.exists()
    assert other_directory_scope.read_bytes() == _SECRET
