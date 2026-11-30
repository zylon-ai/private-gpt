"""HEAD answers a file whose name, id or namespace is not ASCII.

The framework encodes header values as Latin-1. HEAD used to put the file
name, the id (a raw path in a directory namespace) and the namespace
straight into ``X-File-Filename``, ``X-File-Id`` and ``X-File-Namespace``:
a character outside Latin-1 was an unhandled ``UnicodeEncodeError`` (500),
and a Latin-1 one went out as raw Latin-1 bytes. Those three headers follow
the content route's rule for its file name: an ASCII value is sent as it
is, any other as its UTF-8 bytes percent-encoded
(``urllib.parse.quote(value, safe="")``).
"""

import io
from pathlib import Path
from unittest.mock import AsyncMock
from urllib.parse import quote, unquote

import pytest
from fastapi.testclient import TestClient

from private_gpt.components.code_execution.code_execution_component import (
    CodeExecutionComponent,
)
from private_gpt.components.persistence.persistence_component import (
    PersistenceComponent,
)
from private_gpt.launcher import create_app
from tests.fixtures.fast_api_test_client import inject_global_injector
from tests.fixtures.mock_injector import MockInjector
from tests.server.files.conftest import _FILE_CONTENT, _MIME_TYPE, _SESSION_ID

_NAMES = [
    pytest.param("data.csv", "data.csv", id="ascii"),
    pytest.param("100% done.csv", "100% done.csv", id="ascii-percent-and-space"),
    pytest.param("report-é.txt", "report-%C3%A9.txt", id="latin-1"),
    pytest.param("report-😀.txt", "report-%F0%9F%98%80.txt", id="emoji"),
    pytest.param("报告 1.csv", "%E6%8A%A5%E5%91%8A%201.csv", id="non-latin-1"),
]


@pytest.mark.parametrize(("filename", "expected"), _NAMES)
def test_head_session_file_name(
    files_client: TestClient, filename: str, expected: str
) -> None:
    upload = files_client.post(
        f"/v1/files?scope_id={_SESSION_ID}",
        files={"file": (filename, io.BytesIO(_FILE_CONTENT), _MIME_TYPE)},
    )
    assert upload.status_code == 200, upload.text
    file_id = upload.json()["id"]

    resp = files_client.request(
        "HEAD", f"/v1/files/{quote(file_id, safe='')}?scope_id={_SESSION_ID}"
    )

    assert resp.status_code == 200, resp.text
    assert resp.headers["X-File-Filename"] == expected
    assert unquote(expected) == filename
    # A session id is base64: always ASCII, never encoded.
    assert resp.headers["X-File-Id"] == file_id
    assert resp.headers["X-File-Namespace"] == "session"
    assert int(resp.headers["X-File-Size"]) == len(_FILE_CONTENT)
    assert resp.content == b""


@pytest.mark.parametrize(("filename", "expected"), _NAMES)
def test_head_directory_namespace_id_and_name(
    files_namespaces_client: TestClient, filename: str, expected: str
) -> None:
    # In a directory namespace the id is the raw path.
    path = f"año/{filename}"
    put = files_namespaces_client.put(
        f"/v1/files/{quote(path, safe='')}?scope_id={_SESSION_ID}&namespace=artifacts",
        content=_FILE_CONTENT,
        headers={"Content-Type": "text/csv"},
    )
    assert put.status_code == 200, put.text

    resp = files_namespaces_client.request(
        "HEAD",
        f"/v1/files/{quote(path, safe='')}?scope_id={_SESSION_ID}&namespace=artifacts",
    )

    assert resp.status_code == 200, resp.text
    assert resp.headers["X-File-Filename"] == expected
    # Not ASCII as a whole, so the whole id is encoded, its "/" included.
    assert resp.headers["X-File-Id"] == quote(path, safe="")
    assert unquote(resp.headers["X-File-Id"]) == path
    assert resp.headers["X-File-Namespace"] == "artifacts"


def test_head_ascii_id_is_sent_as_it_is(
    files_namespaces_client: TestClient,
) -> None:
    path = "data/2024/report 1.csv"
    files_namespaces_client.put(
        f"/v1/files/{quote(path, safe='')}?scope_id={_SESSION_ID}&namespace=artifacts",
        content=_FILE_CONTENT,
        headers={"Content-Type": "text/csv"},
    )

    resp = files_namespaces_client.request(
        "HEAD",
        f"/v1/files/{quote(path, safe='')}?scope_id={_SESSION_ID}&namespace=artifacts",
    )

    assert resp.status_code == 200, resp.text
    assert resp.headers["X-File-Id"] == path
    assert resp.headers["X-File-Filename"] == "report 1.csv"


@pytest.fixture
def non_ascii_namespace_client(injector: MockInjector, tmp_path: Path) -> TestClient:
    """TestClient with a directory namespace whose name is not ASCII."""
    roots = {name: tmp_path / name for name in ("session", "skills", "informes")}
    for root in roots.values():
        root.mkdir(parents=True)
    injector.bind_settings(
        {
            "filesystems": {
                "namespaces": {
                    "session": {
                        "root": str(roots["session"]),
                        "default_mode": "rw",
                        "storage_backend": True,
                    },
                    "skills": {"root": str(roots["skills"]), "default_mode": "ro"},
                    "报告": {"root": str(roots["informes"]), "default_mode": "rw"},
                }
            },
        }
    )
    ce_mock = injector.bind_mock(CodeExecutionComponent)
    ce_mock.get_or_create_session = AsyncMock(return_value=None)
    injector.get(PersistenceComponent).apply_migrations()
    app = create_app(injector.test_injector)
    app.middleware("http")(inject_global_injector(injector))
    return TestClient(app)


def test_head_non_ascii_namespace(non_ascii_namespace_client: TestClient) -> None:
    namespace = quote("报告", safe="")
    url = f"/v1/files/a.txt?scope_id={_SESSION_ID}&namespace={namespace}"
    put = non_ascii_namespace_client.put(
        url, content=b"hello", headers={"Content-Type": "text/plain"}
    )
    assert put.status_code == 200, put.text

    resp = non_ascii_namespace_client.request("HEAD", url)

    assert resp.status_code == 200, resp.text
    assert resp.headers["X-File-Namespace"] == "%E6%8A%A5%E5%91%8A"
    assert resp.headers["X-File-Id"] == "a.txt"
    assert resp.headers["X-File-Filename"] == "a.txt"
