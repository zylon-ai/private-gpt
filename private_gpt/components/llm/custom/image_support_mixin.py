from typing import Any

from llama_index.core.llms import LLMMetadata
from llama_index.core.multi_modal_llms import MultiModalLLMMetadata
from pydantic import BaseModel, Field


class ImageLLMMetadata(LLMMetadata, MultiModalLLMMetadata):  # type: ignore[misc]
    """Metadata of a chat model that also reads images.

    ``MultiModalLLMMetadata`` alone has no ``system_role``, which llama_index
    reads from chat models, so this is both types.
    """


def with_image_support(metadata: LLMMetadata, support_image: int | None) -> LLMMetadata:
    return ImageLLMMetadata(**metadata.model_dump()) if support_image else metadata


class ImageSupportMixin(BaseModel):
    """Reports multimodal metadata when the model is configured to read images.

    llama_index's OpenAI classes always return ``LLMMetadata``, so
    ``supports_images`` refused every image whatever ``support_image`` said.
    List it before the llama_index base: it wraps that class's ``metadata``.
    """

    support_image: int | None = Field(
        default=None, description="How many images a message can carry."
    )

    @property
    def metadata(self) -> LLMMetadata:
        base: Any = super()
        return with_image_support(base.metadata, self.support_image)
