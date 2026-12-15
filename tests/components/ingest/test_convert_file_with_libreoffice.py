import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import pytest

from private_gpt.components.ingest import utils
from private_gpt.components.ingest.utils import FileInfo, convert_file_with_libreoffice

_PROFILE_ARG = "-env:UserInstallation="


def _file_info(folder: Path, name: str = "report.doc") -> FileInfo:
    path = folder / name
    path.write_bytes(b"legacy document")
    return FileInfo(file_name=name, extension=path.suffix, file_data=path)


def _profile(command: list[str]) -> str:
    return next(a for a in command if a.startswith(_PROFILE_ARG))


def _profile_path(argument: str) -> Path:
    return Path(unquote(urlparse(argument.removeprefix(_PROFILE_ARG)).path))


class _FakeSoffice:
    """Stands in for ``subprocess.run``, recording the profile each call used."""

    def __init__(self, write_output: bool = True, returncode: int = 0) -> None:
        self.profiles: list[str] = []
        self.write_output = write_output
        self.returncode = returncode
        self.barrier: threading.Barrier | None = None

    def __call__(self, command: list[str], **kwargs: Any) -> None:
        self.profiles.append(_profile(command))
        assert _profile_path(self.profiles[-1]).is_dir()
        if self.barrier is not None:
            # Hold every call until all of them run at once.
            self.barrier.wait(timeout=10)
        if self.returncode:
            raise subprocess.CalledProcessError(self.returncode, command)
        if self.write_output:
            out_dir = Path(command[command.index("--outdir") + 1])
            source = Path(command[-1])
            target = command[command.index("--convert-to") + 1]
            (out_dir / f"{source.stem}.{target}").write_bytes(b"converted")


def test_conversions_running_at_once_never_share_a_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakeSoffice()
    fake.barrier = threading.Barrier(4)
    monkeypatch.setattr(utils.subprocess, "run", fake)
    infos = []
    for i in range(4):
        folder = tmp_path / str(i)
        folder.mkdir()
        infos.append(_file_info(folder))

    with ThreadPoolExecutor(4) as pool:
        outputs = list(
            pool.map(lambda info: convert_file_with_libreoffice(info, ".docx"), infos)
        )

    assert len(set(fake.profiles)) == 4
    assert all(output.suffix == ".docx" and output.is_file() for output in outputs)


@pytest.mark.parametrize(
    "fake",
    [_FakeSoffice(), _FakeSoffice(write_output=False), _FakeSoffice(returncode=1)],
    ids=["converted", "no-output", "failed"],
)
def test_the_profile_is_removed_when_the_conversion_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake: _FakeSoffice
) -> None:
    monkeypatch.setattr(utils.subprocess, "run", fake)

    convert_file_with_libreoffice(_file_info(tmp_path), ".docx")

    assert not _profile_path(fake.profiles[0]).exists()


def test_an_exit_without_output_returns_the_original_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakeSoffice(write_output=False)
    monkeypatch.setattr(utils.subprocess, "run", fake)
    info = _file_info(tmp_path)

    assert convert_file_with_libreoffice(info, ".docx") == info.file_data
    with pytest.raises(RuntimeError, match="no output"):
        convert_file_with_libreoffice(info, ".docx", raise_in_exception=True)


@pytest.mark.skipif(shutil.which("soffice") is None, reason="LibreOffice not found")
def test_libreoffice_converts_every_file_of_a_concurrent_batch(
    tmp_path: Path,
) -> None:
    infos = []
    for i in range(6):
        folder = tmp_path / str(i)
        folder.mkdir()
        path = folder / f"report{i}.rtf"
        path.write_text(r"{\rtf1\ansi Quarterly report " + str(i) + r"\par}")
        infos.append(FileInfo(file_name=path.name, extension=".rtf", file_data=path))

    with ThreadPoolExecutor(6) as pool:
        outputs = list(
            pool.map(lambda info: convert_file_with_libreoffice(info, ".docx"), infos)
        )

    assert all(output.suffix == ".docx" and output.is_file() for output in outputs)
