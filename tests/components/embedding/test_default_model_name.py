import pytest

from private_gpt.components.embedding.embedding_component import EmbeddingComponent
from private_gpt.components.embedding.registry import EmbeddingRegistry
from private_gpt.settings.settings import EmbeddingModelConfig, Settings, unsafe_settings


def test_an_embedding_model_named_default_stops_start_up() -> None:
    # Regression test: with no default set, a request without a model
    # reached `other` and one asking for `default` the model named so.
    settings = Settings(**unsafe_settings)
    settings.models = [
        EmbeddingModelConfig(name=name, mode="mock", context_window=4)
        for name in ["other", "default"]
    ]
    settings.embedding.default_model = ""
    settings.embedding.auto_discover_models = False

    with pytest.raises(ValueError, match="'default' is reserved"):
        EmbeddingComponent(settings, EmbeddingRegistry())
