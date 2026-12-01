import pytest

from private_gpt.settings.settings import Settings, settings
from private_gpt.settings.settings_loader import merge_settings
from tests.fixtures.mock_injector import MockInjector, unsafe_settings


def test_settings_are_loaded_and_merged() -> None:
    assert settings().server.env_name == "test"


def test_settings_can_be_overriden(injector: MockInjector) -> None:
    injector.bind_settings({"server": {"env_name": "overriden"}})
    mocked_settings = injector.get(Settings)
    assert mocked_settings.server.env_name == "overriden"


def test_chat_scheduler_rejects_unsupported_celery_mode() -> None:
    merged = merge_settings(
        [
            unsafe_settings,
            {
                "scheduler": {"chat": {"mode": "celery"}},
                "stream": {"broker": "redis"},
                "celery": {"use_workers": True},
            },
        ]
    )

    with pytest.raises(ValueError, match=r"Unsupported scheduler\.chat\.mode='celery'"):
        Settings(**merged)


def test_arq_chat_scheduler_requires_redis_stream_backend() -> None:
    merged = merge_settings(
        [
            unsafe_settings,
            {
                "scheduler": {"chat": {"mode": "arq"}},
                "stream": {"broker": "memory"},
            },
        ]
    )

    with pytest.raises(ValueError, match=r"stream\.broker=redis"):
        Settings(**merged)


def test_celery_tool_scheduler_requires_arq_chat() -> None:
    merged = merge_settings(
        [
            unsafe_settings,
            {
                "scheduler": {
                    "chat": {"mode": "local"},
                    "tools": {"mode": "celery"},
                },
            },
        ]
    )

    with pytest.raises(ValueError, match=r"scheduler\.chat\.mode='arq'"):
        Settings(**merged)


def test_tool_scheduler_rejects_unsupported_arq_mode() -> None:
    merged = merge_settings(
        [
            unsafe_settings,
            {"scheduler": {"tools": {"mode": "arq"}}},
        ]
    )

    with pytest.raises(ValueError, match=r"Unsupported scheduler\.tools\.mode='arq'"):
        Settings(**merged)


@pytest.mark.parametrize("timeout", [0, -5])
def test_code_execution_timeout_must_be_positive(timeout: int) -> None:
    """A timeout of zero or less ends every command the moment it starts."""
    merged = merge_settings(
        [unsafe_settings, {"code_execution": {"timeout": timeout}}]
    )

    with pytest.raises(ValueError, match=r"code_execution\.timeout"):
        Settings(**merged)
