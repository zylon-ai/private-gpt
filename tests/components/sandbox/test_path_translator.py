from pathlib import Path

import pytest

from private_gpt.components.sandbox.local import BashExecutorSandbox
from private_gpt.components.sandbox.mount import Mount
from private_gpt.components.sandbox.path_translator import PathTranslator


def _translator() -> PathTranslator:
    return PathTranslator(
        [
            Mount(target="/home/agent/", access="rw", host_path=Path("/tmp/ws")),
            Mount(target="/home/agent/data/", access="ro", host_path=Path("/tmp/ro")),
            Mount(
                target="/home/agent/file.txt",
                access="ro",
                host_path=Path("/tmp/ro/file.txt"),
            ),
        ]
    )


def test_to_real_normalizes_within_the_mount() -> None:
    translator = _translator()
    assert translator.to_real("/home/agent/sub/../notes.txt") == Path(
        "/tmp/ws/notes.txt"
    )
    assert translator.to_real("/home/agent/data/../notes.txt") == Path(
        "/tmp/ws/notes.txt"
    )


@pytest.mark.parametrize(
    "path",
    [
        "/home/agent/../ro/secret.txt",
        "/home/agent/../../etc/passwd",
        "/home/agent/sub/../../etc/passwd",
    ],
)
def test_to_real_refuses_to_escape_the_mount(path: str) -> None:
    with pytest.raises(ValueError, match="does not match any session mount"):
        _translator().to_real(path)


def test_scrub_output_leaves_sibling_paths_intact() -> None:
    translator = _translator()
    assert translator.scrub_output("/tmp/ws_evil/file and /tmp/ws/file") == (
        "/tmp/ws_evil/file and /home/agent/file"
    )
    assert translator.scrub_output("/tmp/ws.bak") == "/tmp/ws.bak"


def test_rewrite_command_leaves_sibling_files_intact() -> None:
    translator = _translator()
    assert translator.rewrite_command("cat /home/agent/file.txt.bak") == (
        "cat /tmp/ws/file.txt.bak"
    )
    assert translator.rewrite_command("cat /home/agent/file.txt") == (
        "cat /tmp/ro/file.txt"
    )


def test_readonly_mount_cannot_be_bypassed_with_dot_segments() -> None:
    sandbox = BashExecutorSandbox.__new__(BashExecutorSandbox)
    sandbox._readonly = ["/home/agent/data/", "/home/agent/file.txt"]
    with pytest.raises(ValueError, match="read-only mount"):
        sandbox._assert_writable("/home/agent/./data/notes.txt")
    with pytest.raises(ValueError, match="read-only mount"):
        sandbox._assert_writable("/home/agent/sub/../data/notes.txt")
    # A sibling file of a read-only file mount stays writable.
    sandbox._assert_writable("/home/agent/file.txt.bak")
