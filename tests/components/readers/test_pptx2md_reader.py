from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from pptx import Presentation

from private_gpt.components.ingest.utils import FileInfo, get_file_info
from private_gpt.components.llm.llm_component import LLMComponent
from private_gpt.components.readers.pptx2md.convert_slide_into_image import (
    EnhancedPPTXTransform,
)
from private_gpt.components.readers.pptx2md.pptx2md_reader import PPTX2MdReader
from private_gpt.di import set_global_injector
from private_gpt.settings.settings import (
    TransformationReadersSettings,
    VisionSettings,
)
from tests.fixtures.mock_injector import MockInjector


def _deck(path: Path) -> Path:
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    slide.shapes.title.text = "Quarterly review"
    slide.placeholders[1].text = "Revenue grew in every region."
    presentation.save(str(path))
    return path


async def test_slides_are_not_rendered_without_a_multimodal_model(
    tmp_path: Path, injector: MockInjector, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With a vision mode set but no model that reads images, the slide images
    # would go unused, so the reader must not render them.
    llm_component = MagicMock()
    llm_component.filter.return_value = []
    injector.bind_mock(LLMComponent, llm_component)
    set_global_injector(injector.test_injector)

    rendered: list[FileInfo] = []

    async def record_render(self: Any, file_info: FileInfo) -> tuple[FileInfo, None]:
        rendered.append(file_info)
        return file_info, None

    monkeypatch.setattr(EnhancedPPTXTransform, "transform_file", record_render)

    reader = PPTX2MdReader(
        reader_settings=TransformationReadersSettings(
            vision=VisionSettings(mode="lite")
        )
    )
    deck = _deck(tmp_path / "deck.pptx")
    nodes = [
        node
        async for node in reader.lazy_load_data(
            get_file_info(deck, "deck.pptx"), execute_transformations=False
        )
    ]

    assert rendered == []
    assert "Quarterly review" in nodes[0].get_content()
