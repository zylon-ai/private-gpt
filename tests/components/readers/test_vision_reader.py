from pathlib import Path

import pytest

from private_gpt.components.ingest.utils import get_file_info
from private_gpt.components.readers.vision.vision_reader import (
    VisionReader,
    VisionReaderDisabledError,
)
from private_gpt.settings.settings import TransformationReadersSettings

TEST_FILE_PATH = Path(__file__).parents[0] / "files"


async def test_vision_reader_accepts_the_parse_component_call() -> None:
    # The parse component passes `warnings=` to every reader; the vision reader
    # must accept it and refuse for its own reason (vision disabled).
    reader = VisionReader(reader_settings=TransformationReadersSettings())
    file_info = get_file_info(
        TEST_FILE_PATH / "file_general_elements.pdf", "file_general_elements.pdf"
    )

    with pytest.raises(VisionReaderDisabledError):
        async for _node in reader.lazy_load_data(
            file_info,
            extra_info={},
            notification=None,
            warnings=[],
            execute_transformations=True,
        ):
            pass
