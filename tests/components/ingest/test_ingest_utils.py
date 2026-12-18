from pathlib import Path

from private_gpt.components.ingest.utils import get_file_info


def test_guest_mime_type_comes_from_uploaded_name(tmp_path: Path) -> None:
    stored = tmp_path / "9f2c1a-upload"
    stored.write_text("not really a pdf", encoding="utf-8")

    file_info = get_file_info(stored, file_name="report.pdf")

    assert file_info.extension == ".pdf"
    assert file_info.guest_mime_type == "application/pdf"


def test_guest_mime_type_falls_back_to_stored_path(tmp_path: Path) -> None:
    stored = tmp_path / "notes.txt"
    stored.write_text("hello", encoding="utf-8")

    file_info = get_file_info(stored, file_name=None)

    assert file_info.guest_mime_type == "text/plain"
