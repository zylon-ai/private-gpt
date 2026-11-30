from private_gpt.components.embedding.embedding_component import EmbeddingComponent
from private_gpt.components.embedding.registry import EmbeddingRegistry
from private_gpt.settings.settings import EmbeddingModelConfig, Settings, unsafe_settings


def _component(names: list[str]) -> EmbeddingComponent:
    settings = Settings(**unsafe_settings)
    settings.models = [
        EmbeddingModelConfig(name=name, mode="mock", context_window=4) for name in names
    ]
    settings.embedding.default_model = ""
    settings.embedding.auto_discover_models = False
    return EmbeddingComponent(settings, EmbeddingRegistry())


def test_the_auto_selected_default_answers_to_default() -> None:
    # Regression test: with no default configured, the first model became
    # the default only after registration, so `default` was never
    # registered and `POST /v1/embeddings` without a model (its `model`
    # defaults to "default") answered 400, even with one model.
    component = _component(["only"])

    assert component.registry.get("default") is component.registry.get("only")
    assert component.get_embed("default") is component.get_embed()


def test_with_several_models_the_first_is_the_default() -> None:
    component = _component(["first", "second"])

    assert component.registry.get("default") is component.registry.get("first")
