"""S3ObjectStorage lists and deletes a folder, not every key sharing its text.

S3 matches a ``Prefix`` as raw text. ``list_files``, ``list_files_meta`` and
``delete_prefix`` passed their prefix to it unchanged, so the prefix
``uploads/a`` also matched ``uploads/ab/...``: session ``a``'s listing showed
session ``ab``'s files, as paths (``b/foreign.txt``) pointing into ``a``, and
``delete_prefix("uploads/a")`` deleted them. Every caller means a folder
(``uploads/{scope}``, ``skills/{collection}/{skill}/{version}``), which is
what the local storage lists.

S3 itself is not run here: boto3 is not installed in the test environment.
The storage runs on the real ``S3Helper``, whose S3 client is a stand-in
holding keys in memory. Its ``list_objects_v2`` filters them by raw
``startswith``, which is the S3 behaviour the bug depends on.
"""

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import pytest

from private_gpt.components.storage.object_storage import S3ObjectStorage
from private_gpt.components.storage.s3_helper import S3Helper

_BUCKET = "test-bucket"
_MODIFIED = datetime(2026, 1, 15, 10, 30, tzinfo=UTC)


class _MissingKey(Exception):
    response = {"Error": {"Code": "404"}}


class _Paginator:
    def __init__(self, objects: dict[str, bytes]) -> None:
        self._objects = objects

    async def paginate(self, Bucket: str, Prefix: str):  # noqa: N803
        assert Bucket == _BUCKET
        # As S3: the prefix is raw text, with no folder boundary. Two pages,
        # as a paginator may answer.
        keys = sorted(key for key in self._objects if key.startswith(Prefix))
        half = (len(keys) + 1) // 2
        yield {"Contents": [{"Key": key} for key in keys[:half]]}
        yield {"Contents": [{"Key": key} for key in keys[half:]]}


class _FakeS3Client:
    """The few S3 calls the storage makes, on keys held in memory."""

    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects

    def get_paginator(self, operation: str) -> _Paginator:
        assert operation == "list_objects_v2"
        return _Paginator(self.objects)

    async def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:  # noqa: N803
        if Key not in self.objects:
            raise _MissingKey
        return {
            "ContentLength": len(self.objects[Key]),
            "LastModified": _MODIFIED,
            "ContentType": "text/plain",
            "ETag": '"etag"',
        }

    async def delete_object(self, Bucket: str, Key: str) -> None:  # noqa: N803
        self.objects.pop(Key, None)


@pytest.fixture
def objects() -> dict[str, bytes]:
    return {
        # Session "a": a file and a genuine nested key.
        "uploads/a/own.txt": b"own",
        "uploads/a/b/nested.txt": b"nested",
        # Session "ab", whose id starts with the text of "a".
        "uploads/ab/foreign.txt": b"foreign",
        "uploads/ab/b/deep.txt": b"deep",
        # Another folder altogether.
        "outputs/a/result.txt": b"result",
    }


@pytest.fixture
def storage(objects: dict[str, bytes]) -> S3ObjectStorage:
    client = _FakeS3Client(objects)

    @asynccontextmanager
    async def get_async_s3_client() -> Any:
        yield client

    helper = S3Helper.__new__(S3Helper)
    helper._get_async_s3_client = get_async_s3_client  # type: ignore[method-assign]
    return S3ObjectStorage(helper, _BUCKET)


async def test_list_files_lists_the_folder_only(storage: S3ObjectStorage) -> None:
    assert sorted(await storage.list_files("uploads/a")) == ["b/nested.txt", "own.txt"]
    assert sorted(await storage.list_files("uploads/ab")) == [
        "b/deep.txt",
        "foreign.txt",
    ]
    assert await storage.list_files("uploads/a/b") == ["nested.txt"]
    assert await storage.list_files("uploads/missing") == []


async def test_list_files_meta_lists_the_folder_only(
    storage: S3ObjectStorage,
) -> None:
    listed = await storage.list_files_meta("uploads/a")

    assert sorted(info.path for info in listed) == ["b/nested.txt", "own.txt"]
    sizes = {info.path: info.size_bytes for info in listed}
    assert sizes == {"b/nested.txt": len(b"nested"), "own.txt": len(b"own")}

    other = await storage.list_files_meta("uploads/ab")
    assert sorted(info.path for info in other) == ["b/deep.txt", "foreign.txt"]


async def test_delete_prefix_deletes_the_folder_only(
    storage: S3ObjectStorage, objects: dict[str, bytes]
) -> None:
    await storage.delete_prefix("uploads/a")

    assert sorted(objects) == [
        "outputs/a/result.txt",
        "uploads/ab/b/deep.txt",
        "uploads/ab/foreign.txt",
    ]


@pytest.mark.parametrize("prefix", ["uploads/a", "uploads/a/"])
async def test_a_trailing_slash_names_the_same_folder(
    storage: S3ObjectStorage, objects: dict[str, bytes], prefix: str
) -> None:
    assert sorted(await storage.list_files(prefix)) == ["b/nested.txt", "own.txt"]
    listed = await storage.list_files_meta(prefix)
    assert sorted(info.path for info in listed) == ["b/nested.txt", "own.txt"]

    await storage.delete_prefix(prefix)
    assert "uploads/a/own.txt" not in objects
    assert "uploads/ab/foreign.txt" in objects


async def test_an_empty_prefix_is_the_whole_bucket(
    storage: S3ObjectStorage, objects: dict[str, bytes]
) -> None:
    assert sorted(await storage.list_files("")) == sorted(objects)
