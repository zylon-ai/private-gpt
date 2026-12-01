"""What a mount's ``UriSource`` reads when hydration fetches it.

A plain text that happens to be valid base64 (a path such as
``/tmp/abcd``) went through the URI loader's base64 check and was decoded
instead of read; only a ``data:`` address is base64 in a mount's source,
any other text without a scheme is a path of this machine. A ``file://``
address of a file failed (the loader opened the address as a path).
"""

import base64
from pathlib import Path

import pytest

from private_gpt.components.sandbox.mount import UriSource
from private_gpt.server.ingest.uri_loader import load_file_from_uri


async def test_a_path_that_is_valid_base64_is_read_as_a_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "abc").mkdir()
    (tmp_path / "abc" / "defg").write_bytes(b"from disk")
    # Eight characters of the base64 alphabet: b64decode accepts them.
    assert base64.b64decode("abc/defg", validate=True)

    files = await UriSource.from_uri("abc/defg").fetch()

    assert [(f.path, f.content) for f in files] == [("defg", b"from disk")]


async def test_a_data_address_is_still_base64() -> None:
    files = await UriSource.from_uri(
        "data:text/plain;base64,aGk=", filename="hi.txt"
    ).fetch()

    assert [(f.path, f.content) for f in files] == [("hi.txt", b"hi")]


async def test_a_file_address_of_a_file_is_read(tmp_path: Path) -> None:
    source = tmp_path / "notes.md"
    source.write_bytes(b"# notes")

    files = await UriSource.from_uri(f"file://{source}").fetch()

    assert [(f.path, f.content) for f in files] == [("notes.md", b"# notes")]


def test_the_loader_reads_a_file_address(tmp_path: Path) -> None:
    source = tmp_path / "a.txt"
    source.write_bytes(b"a")

    assert load_file_from_uri(f"file://{source}").read() == b"a"
