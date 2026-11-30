from __future__ import annotations

import hashlib
import os
import shutil
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import magic  # ty:ignore[unresolved-import]
from anyio import to_thread

from private_gpt.components.filesystems.path_resolver import PathEscapeError
from private_gpt.components.storage.models import FileInfo

if TYPE_CHECKING:
    from private_gpt.components.storage.models import StoredFile
    from private_gpt.components.storage.s3_helper import S3Helper


class ObjectStorage(ABC):
    @abstractmethod
    async def write_bundle(self, prefix: str, files: list[StoredFile]) -> None: ...

    @abstractmethod
    async def delete_prefix(self, prefix: str) -> None: ...

    @abstractmethod
    async def read_file(self, prefix: str, path: str) -> bytes: ...

    @abstractmethod
    async def list_files(self, prefix: str) -> list[str]:
        """List all file paths relative to prefix."""
        ...

    @abstractmethod
    async def write_file(
        self,
        prefix: str,
        path: str,
        content: bytes,
        mime_type: str = "application/octet-stream",
    ) -> None:
        """Write a single file at prefix/path. Creates parent directories as needed."""
        ...

    @abstractmethod
    async def stat_file(self, prefix: str, path: str) -> FileInfo | None:
        """Return metadata for a single file, or None if it does not exist."""
        ...

    @abstractmethod
    async def list_files_meta(self, prefix: str) -> list[FileInfo]:
        """List files under prefix with metadata (non-recursive, top-level only)."""
        ...

    @abstractmethod
    async def delete_file(self, prefix: str, path: str) -> bool:
        """Delete a single file. Returns True if the file existed and was deleted."""
        ...


class LocalObjectStorage(ObjectStorage):
    def __init__(self, root_path: str) -> None:
        self._root_path = root_path

    def _contained(self, prefix: str, path: str = "") -> Path:
        """Return ``root / prefix / path``, refusing a target outside the root.

        Prefixes and paths come from request values (a session scope, a decoded
        file ID). ``..`` segments, an absolute part (which replaces everything
        joined before it) and a symlink leaving the root would otherwise read,
        write or delete files the storage does not own.
        """
        joined = Path(self._root_path) / prefix / path
        root = os.path.realpath(self._root_path)
        if not Path(os.path.realpath(joined)).is_relative_to(root):
            raise PathEscapeError(
                f"Storage path {str(Path(prefix) / path)!r} is outside the storage root."
            )
        return joined

    async def write_bundle(self, prefix: str, files: list[StoredFile]) -> None:
        await to_thread.run_sync(self._write_bundle_sync, prefix, files)

    def _write_bundle_sync(self, prefix: str, files: list[StoredFile]) -> None:
        for file in files:
            destination = self._contained(prefix, file.path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(file.content)

    async def delete_prefix(self, prefix: str) -> None:
        await to_thread.run_sync(self._delete_prefix_sync, prefix)

    def _delete_prefix_sync(self, prefix: str) -> None:
        path = self._contained(prefix)
        if path.exists():
            shutil.rmtree(path)

    async def read_file(self, prefix: str, path: str) -> bytes:
        return await to_thread.run_sync(self._read_file_sync, prefix, path)

    def _read_file_sync(self, prefix: str, path: str) -> bytes:
        target = self._contained(prefix, path)
        return target.read_bytes()

    async def list_files(self, prefix: str) -> list[str]:
        return await to_thread.run_sync(self._list_files_sync, prefix)

    def _list_files_sync(self, prefix: str) -> list[str]:
        root = self._contained(prefix)
        if not root.exists():
            return []
        return [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()]

    async def write_file(
        self,
        prefix: str,
        path: str,
        content: bytes,
        mime_type: str = "application/octet-stream",
    ) -> None:
        await to_thread.run_sync(self._write_file_sync, prefix, path, content)

    def _write_file_sync(self, prefix: str, path: str, content: bytes) -> None:
        dest = self._contained(prefix, path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)

    async def stat_file(self, prefix: str, path: str) -> FileInfo | None:
        return await to_thread.run_sync(self._stat_file_sync, prefix, path)

    def _stat_file_sync(self, prefix: str, path: str) -> FileInfo | None:
        target = self._contained(prefix, path)
        if not target.exists() or not target.is_file():
            return None
        stat = target.stat()
        try:
            mime = magic.Magic(mime=True).from_file(str(target))
        except Exception:
            mime = "application/octet-stream"
        try:
            etag = hashlib.md5(target.read_bytes()).hexdigest()
        except OSError:
            etag = None
        return FileInfo(
            path=path,
            size_bytes=stat.st_size,
            created_at=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
            mime_type=mime,
            etag=etag,
        )

    async def list_files_meta(self, prefix: str) -> list[FileInfo]:
        return await to_thread.run_sync(self._list_files_meta_sync, prefix)

    def _list_files_meta_sync(self, prefix: str) -> list[FileInfo]:
        root = self._contained(prefix)
        if not root.exists():
            return []
        results: list[FileInfo] = []
        for entry in root.rglob("*"):
            if not entry.is_file():
                continue
            stat = entry.stat()
            try:
                mime = magic.Magic(mime=True).from_file(str(entry))
            except Exception:
                mime = "application/octet-stream"
            try:
                etag = hashlib.md5(entry.read_bytes()).hexdigest()
            except OSError:
                etag = None
            results.append(
                FileInfo(
                    path=str(entry.relative_to(root)),
                    size_bytes=stat.st_size,
                    created_at=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
                    mime_type=mime,
                    etag=etag,
                )
            )
        return results

    async def delete_file(self, prefix: str, path: str) -> bool:
        return await to_thread.run_sync(self._delete_file_sync, prefix, path)

    def _delete_file_sync(self, prefix: str, path: str) -> bool:
        target = self._contained(prefix, path)
        if not target.exists():
            return False
        target.unlink()
        return True


class S3ObjectStorage(ObjectStorage):
    def __init__(self, s3_helper: S3Helper, bucket_name: str) -> None:
        self._s3_helper = s3_helper
        self._bucket_name = bucket_name

    async def write_bundle(self, prefix: str, files: list[StoredFile]) -> None:
        for file in files:
            await self._s3_helper.async_upload_file_to_s3(
                filename=file.path,
                bytes_data=file.content,
                bucket_name=self._bucket_name,
                object_name=f"{prefix}/{file.path}",
                mime_type=file.mime_type,
            )

    @staticmethod
    def _folder_prefix(prefix: str) -> str:
        """The S3 ``Prefix`` that lists the folder *prefix* names.

        S3 matches a prefix as raw text, so ``uploads/a`` would also match
        ``uploads/ab/...``. A prefix here is a folder (``uploads/{scope}``,
        ``skills/{collection}/{skill}/{version}``), so it is listed with its
        trailing ``/``. An empty prefix stays the whole bucket.
        """
        if not prefix or prefix.endswith("/"):
            return prefix
        return f"{prefix}/"

    async def delete_prefix(self, prefix: str) -> None:
        keys = await self._s3_helper.async_list_objects_by_prefix(
            bucket_name=self._bucket_name,
            prefix=self._folder_prefix(prefix),
        )
        for key in keys:
            await self._s3_helper.async_remove_file_from_s3(
                f"s3://{self._bucket_name}/{key}"
            )

    async def read_file(self, prefix: str, path: str) -> bytes:
        binary = await self._s3_helper.async_load_file_from_s3(
            f"s3://{self._bucket_name}/{prefix}/{path}"
        )
        return binary.read()

    async def list_files(self, prefix: str) -> list[str]:
        folder = self._folder_prefix(prefix)
        keys = await self._s3_helper.async_list_objects_by_prefix(
            bucket_name=self._bucket_name,
            prefix=folder,
        )
        return [key[len(folder) :].lstrip("/") for key in keys]

    async def write_file(
        self,
        prefix: str,
        path: str,
        content: bytes,
        mime_type: str = "application/octet-stream",
    ) -> None:
        await self._s3_helper.async_upload_file_to_s3(
            filename=path,
            bytes_data=content,
            bucket_name=self._bucket_name,
            object_name=f"{prefix}/{path}",
            mime_type=mime_type,
        )

    async def stat_file(self, prefix: str, path: str) -> FileInfo | None:
        meta = await self._s3_helper.async_head_object(
            self._bucket_name, f"{prefix}/{path}"
        )
        return self._file_info(path, meta)

    async def list_files_meta(self, prefix: str) -> list[FileInfo]:
        folder = self._folder_prefix(prefix)
        keys = await self._s3_helper.async_list_objects_by_prefix(
            bucket_name=self._bucket_name,
            prefix=folder,
        )
        results: list[FileInfo] = []
        for key in keys:
            relative_path = key[len(folder) :].lstrip("/")
            if not relative_path:
                continue
            meta = await self._s3_helper.async_head_object(self._bucket_name, key)
            file_info = self._file_info(relative_path, meta)
            if file_info is not None:
                results.append(file_info)
        return results

    async def delete_file(self, prefix: str, path: str) -> bool:
        return await self._s3_helper.async_delete_key(
            self._bucket_name, f"{prefix}/{path}"
        )

    @staticmethod
    def _file_info(path: str, meta: dict[str, object] | None) -> FileInfo | None:
        if meta is None:
            return None
        last_modified = meta.get("last_modified")
        created_at = (
            last_modified
            if isinstance(last_modified, datetime)
            else datetime.now(tz=UTC)
        )
        raw_etag = meta.get("etag")
        etag = str(raw_etag).strip('"') if raw_etag else None
        return FileInfo(
            path=path,
            size_bytes=int(str(meta.get("content_length", 0))),
            created_at=created_at,
            mime_type=str(meta.get("content_type", "application/octet-stream")),
            etag=etag,
        )
