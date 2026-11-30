"""A write to a session-layout namespace answers the namespace it was asked.

``upload_file`` and ``put_file`` built their answer without the request's
namespace, so a write to a second ``storage_backend`` namespace said
``namespace: session`` and ``scope.type: session``, while the metadata and
the listing of the same file said the namespace asked for.

These tests pin the label only. Where the bytes of a second storage-backed
namespace are kept (the service has one object client, rooted at the first
such namespace) is not what they are about.
"""

import io
from pathlib import Path
from unittest.mock import AsyncMock
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from private_gpt.components.code_execution.code_execution_component import (
    CodeExecutionComponent,
)
from private_gpt.components.persistence.persistence_component import (
    PersistenceComponent,
)
from private_gpt.launcher import create_app
from private_gpt.server.files.file_models import FileListResponse, FileMetadata
from tests.fixtures.fast_api_test_client import inject_global_injector
from tests.fixtures.mock_injector import MockInjector
from tests.server.files.conftest import _FILE_CONTENT, _MIME_TYPE, _SESSION_ID

_SECOND = "archive"


@pytest.fixture
def two_session_layouts_client(injector: MockInjector, tmp_path: Path) -> TestClient:
    """TestClient with two namespaces in the session layout."""
    roots = {name: tmp_path / name for name in ("session", _SECOND, "skills")}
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
                    _SECOND: {
                        "root": str(roots[_SECOND]),
                        "default_mode": "rw",
                        "storage_backend": True,
                    },
                    "skills": {"root": str(roots["skills"]), "default_mode": "ro"},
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


def _assert_labelled(meta: FileMetadata, namespace: str) -> None:
    assert meta.namespace == namespace
    assert meta.scope.type == namespace
    assert meta.scope.id == _SESSION_ID


@pytest.mark.parametrize("namespace", ["session", _SECOND])
def test_upload_answers_the_namespace_asked(
    two_session_layouts_client: TestClient, namespace: str
) -> None:
    client = two_session_layouts_client
    resp = client.post(
        f"/v1/files?scope_id={_SESSION_ID}&namespace={namespace}",
        files={"file": ("data.csv", io.BytesIO(_FILE_CONTENT), _MIME_TYPE)},
    )
    assert resp.status_code == 200, resp.text
    uploaded = FileMetadata.model_validate(resp.json())
    _assert_labelled(uploaded, namespace)

    # The same file read back says the same.
    read = client.get(
        f"/v1/files/{quote(uploaded.id, safe='')}"
        f"?scope_id={_SESSION_ID}&namespace={namespace}"
    )
    assert read.status_code == 200, read.text
    assert FileMetadata.model_validate(read.json()) == uploaded


@pytest.mark.parametrize("namespace", ["session", _SECOND])
def test_put_answers_the_namespace_asked(
    two_session_layouts_client: TestClient, namespace: str
) -> None:
    client = two_session_layouts_client
    resp = client.put(
        f"/v1/files/data/report.md?scope_id={_SESSION_ID}&namespace={namespace}",
        content=b"# report\n",
        headers={"Content-Type": "text/markdown"},
    )
    assert resp.status_code == 200, resp.text
    written = FileMetadata.model_validate(resp.json())
    _assert_labelled(written, namespace)

    listing = client.get(f"/v1/files?scope_id={_SESSION_ID}&namespace={namespace}")
    assert listing.status_code == 200, listing.text
    assert FileListResponse.model_validate(listing.json()).data == [written]


def test_upload_without_a_namespace_answers_session(
    two_session_layouts_client: TestClient,
) -> None:
    resp = two_session_layouts_client.post(
        f"/v1/files?scope_id={_SESSION_ID}",
        files={"file": ("data.csv", io.BytesIO(_FILE_CONTENT), _MIME_TYPE)},
    )
    assert resp.status_code == 200, resp.text
    _assert_labelled(FileMetadata.model_validate(resp.json()), "session")
