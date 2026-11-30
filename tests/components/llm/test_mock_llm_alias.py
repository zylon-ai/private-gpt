from private_gpt.components.llm.llm_component import LLMComponent
from private_gpt.components.llm.registry import LLMRegistry
from private_gpt.settings.settings import LLMModelConfig, Settings, unsafe_settings


def _component(models: list[LLMModelConfig]) -> LLMComponent:
    settings = Settings(**unsafe_settings)
    settings.models = models
    settings.llm.default_model = models[0].name
    settings.llm.auto_discover_models = False
    return LLMComponent(settings, LLMRegistry())


def test_every_mock_llm_is_registered() -> None:
    # Regression test: the mock factory gave every mock LLM the alias
    # `mock`, so each one after the first collided with it and was dropped.
    component = _component(
        [
            LLMModelConfig(name="first", mode="mock"),
            LLMModelConfig(name="second", mode="mock"),
        ]
    )

    assert set(component.llm_models) == {"first", "second"}
    assert component.registry.get("second") is not None
    assert component.registry.get("mock") is None


def test_a_mock_llm_answers_to_its_configured_alias() -> None:
    component = _component([LLMModelConfig(name="first", mode="mock", alias="quick")])

    assert component.registry.get("quick") is component.registry.get("first")
