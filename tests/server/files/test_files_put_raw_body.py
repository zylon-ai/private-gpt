"""PUT stores the request body as sent, whatever its Content-Type.

The handler declared ``content: bytes = Body(...)``, so the framework read a
body sent as JSON (``application/json`` or ``application/<x>+json``) before
the handler saw it: a JSON string was stored as its text, without its
quotes; an object or a number was refused (400, ``bytes_type``); ``null``
was a missing body; malformed JSON was refused. A ``.json`` document could
not be PUT with its own content type. The handler now reads the raw body.

An empty body is still refused, with the answer it had: 400, ``missing`` at
``body``. It is now checked in the handler, after the query: a request with
an invalid query and an empty body answers the query's problems only.
"""

from pathlib import Path
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from tests.server.files.conftest import _SESSION_ID

_JSON_BODIES = [
    pytest.param("application/json", b'{"x": 1}', id="json-object"),
    pytest.param("application/json", b'"hello"', id="json-string"),
    pytest.param("application/json", b"5", id="json-number"),
    pytest.param("application/json", b"null", id="json-null"),
    pytest.param("application/json", b"[1, 2]\n", id="json-array"),
    pytest.param("application/json", b'{"x"', id="json-malformed"),
    pytest.param("application/json; charset=utf-8", b'{"x": 1}', id="json-charset"),
    pytest.param("application/vnd.api+json", b'"hi"', id="plus-json-string"),
    pytest.param("application/geo+json", b'{"type": "Point"}', id="plus-json-object"),
    pytest.param("application/octet-stream", b"\x00\xff\x10", id="binary"),
    pytest.param("text/plain", b'"quoted"', id="text"),
    pytest.param(None, b"raw", id="no-content-type"),
]

_MISSING_BODY = [
    {"type": "missing", "loc": "('body',)", "msg": "Field required", "input": None}
]


def _headers(content_type: str | None) -> dict[str, str]:
    return {"Content-Type": content_type} if content_type else {}


def _tree(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


@pytest.mark.parametrize(("content_type", "body"), _JSON_BODIES)
def test_put_session_stores_the_body_as_sent(
    files_client: TestClient, volume_root: Path, content_type: str | None, body: bytes
) -> None:
    resp = files_client.put(
        f"/v1/files/doc.json?scope_id={_SESSION_ID}",
        content=body,
        headers=_headers(content_type),
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["size_bytes"] == len(body)
    assert (volume_root / "uploads" / _SESSION_ID / "doc.json").read_bytes() == body

    file_id = quote(resp.json()["id"], safe="")
    content = files_client.get(f"/v1/files/{file_id}/content?scope_id={_SESSION_ID}")
    assert content.status_code == 200
    assert content.content == body


@pytest.mark.parametrize(("content_type", "body"), _JSON_BODIES)
def test_put_directory_namespace_stores_the_body_as_sent(
    files_namespaces_client: TestClient,
    volume_root: Path,
    content_type: str | None,
    body: bytes,
) -> None:
    url = f"/v1/files/data/doc.json?scope_id={_SESSION_ID}&namespace=artifacts"
    resp = files_namespaces_client.put(
        url, content=body, headers=_headers(content_type)
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["size_bytes"] == len(body)
    if content_type:
        # A directory namespace answers the request's Content-Type verbatim.
        assert resp.json()["mime_type"] == content_type
    stored = volume_root / "artifacts_ns" / _SESSION_ID / "data" / "doc.json"
    assert stored.read_bytes() == body


@pytest.mark.parametrize(
    "content_type",
    [None, "application/octet-stream", "application/json", "text/plain"],
)
@pytest.mark.parametrize("namespace", ["session", "artifacts"])
def test_put_empty_body_is_refused_as_missing(
    files_namespaces_client: TestClient,
    volume_root: Path,
    content_type: str | None,
    namespace: str,
) -> None:
    before = _tree(volume_root)
    resp = files_namespaces_client.put(
        f"/v1/files/empty.bin?scope_id={_SESSION_ID}&namespace={namespace}",
        content=b"",
        headers=_headers(content_type),
    )
    assert resp.status_code == 400, resp.text
    # The whole answer a missing body had under ``Body(...)``.
    assert resp.json() == {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": "Invalid Request Error",
            "detail": {
                "code": "INVALID_REQUEST_ERROR",
                "explanation": _MISSING_BODY,
            },
        },
        "request_id": None,
        "exception": {
            "type": "InvalidRequest",
            "message": "Request validation failed",
        },
        "detail": _MISSING_BODY,
    }
    assert _tree(volume_root) == before


def test_put_invalid_query_is_answered_before_the_empty_body(
    files_client: TestClient,
) -> None:
    resp = files_client.put("/v1/files/empty.bin", content=b"")
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == [
        {
            "type": "missing",
            "loc": "('query', 'scope_id')",
            "msg": "Field required",
            "input": None,
        }
    ]


def test_put_openapi_describes_a_binary_body(files_client: TestClient) -> None:
    spec = files_client.get("/openapi.json").json()
    put = spec["paths"]["/v1/files/{file_id}"]["put"]
    assert put["requestBody"] == {
        "required": True,
        "description": "Request payload.",
        "content": {
            "application/octet-stream": {
                "schema": {
                    "type": "string",
                    "contentMediaType": "application/octet-stream",
                    "description": (
                        "Raw file bytes stored at the key (S3/blob-style "
                        "put-object). The media type is taken from the request "
                        "Content-Type header."
                    ),
                    "title": "Content",
                }
            }
        },
    }
    # The validation answer stays documented.
    assert "422" in put["responses"]
    parameters = {p["name"] for p in put["parameters"]}
    assert parameters == {"file_id", "scope_id", "namespace"}
