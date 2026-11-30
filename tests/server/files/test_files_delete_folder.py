"""A single delete of a folder in a directory namespace is 404, as any path that is no file.

``DELETE /v1/files/{path}`` checked ``target.exists()`` and then called
``target.unlink()``. On a folder ``unlink`` fails with an operating-system
error nothing caught: ``PermissionError`` on macOS (403), ``IsADirectoryError``
on Linux (500), each printing the server's path of the folder. A folder is not
a file there: the metadata and the content of the same path already answer
404 ``File not found``. The delete now answers the same, and removes nothing.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

_NAMESPACE = "artifacts"
_SCOPE = "6f1c2f0e-8a57-4a52-9d0c-0d6f3b0e7a13"
_QUERY = f"scope_id={_SCOPE}&namespace={_NAMESPACE}"


@pytest.fixture
def scope_root(files_namespaces_client: TestClient, volume_root: Path) -> Path:
    """The scope's folder, holding one file in a folder: ``reports/q1.txt``."""
    resp = files_namespaces_client.put(
        f"/v1/files/reports/q1.txt?{_QUERY}", content=b"first quarter\n"
    )
    assert resp.status_code == 200, resp.text
    return volume_root / "artifacts_ns" / _SCOPE


def _tree(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


@pytest.mark.parametrize("folder", ["reports", "reports/"])
def test_delete_of_a_folder_is_not_found(
    files_namespaces_client: TestClient, scope_root: Path, folder: str
) -> None:
    resp = files_namespaces_client.delete(f"/v1/files/{folder}?{_QUERY}")

    assert resp.status_code == 404, resp.text
    assert resp.json() == {"detail": f"File not found: {folder!r}"}
    # No path of the server in the answer, and nothing removed.
    assert str(scope_root) not in resp.text
    assert _tree(scope_root) == ["reports", "reports/q1.txt"]


def test_delete_of_a_folder_answers_as_its_metadata_and_content(
    files_namespaces_client: TestClient, scope_root: Path
) -> None:
    expected = {"detail": "File not found: 'reports'"}
    for method, path in [
        ("GET", "reports"),
        ("GET", "reports/content"),
        ("DELETE", "reports"),
    ]:
        resp = files_namespaces_client.request(method, f"/v1/files/{path}?{_QUERY}")
        assert resp.status_code == 404, (method, path, resp.text)
        assert resp.json() == expected, (method, path)


def test_delete_of_a_file_in_a_folder_still_deletes(
    files_namespaces_client: TestClient, scope_root: Path
) -> None:
    resp = files_namespaces_client.delete(f"/v1/files/reports/q1.txt?{_QUERY}")

    assert resp.status_code == 200, resp.text
    assert resp.json() == {"id": "reports/q1.txt", "type": "file_deleted"}
    assert _tree(scope_root) == ["reports"]
