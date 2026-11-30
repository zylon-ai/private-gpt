import pytest

from private_gpt.components.llm.llm_component import LLMComponent
from private_gpt.components.llm.registry import LLMRegistry
from private_gpt.settings.settings import LLMModelConfig, Settings, unsafe_settings


def _component(models: list[LLMModelConfig], default_model: str) -> LLMComponent:
    settings = Settings(**unsafe_settings)
    settings.models = models
    settings.llm.default_model = default_model
    settings.llm.auto_discover_models = False
    return LLMComponent(settings, LLMRegistry())


@pytest.mark.parametrize(
    ("names", "default_model"),
    [
        # Regression test: with no default set, a request without a model
        # reached `other` and one asking for `default` the model named so.
        (["other", "default"], ""),
        # With a default set, the model named `default` collided with the
        # default's alias: dropped when it came last, a start-up failure
        # when it came first.
        (["other", "default"], "other"),
        (["default", "other"], "other"),
    ],
)
def test_a_model_named_default_stops_start_up(
    names: list[str], default_model: str
) -> None:
    models = [LLMModelConfig(name=name, mode="mock") for name in names]

    with pytest.raises(ValueError, match="'default' is reserved"):
        _component(models, default_model)
