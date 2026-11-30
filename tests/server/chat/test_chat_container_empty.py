"""A chat request's ``container`` never names the folder of every session.

The container id is the sandbox session id and the Files API's session scope.
``.`` would name the folder that holds every session's files, so it is refused
when the request arrives, with the rule and the message of a container with
``..`` or ``/``. An empty container stays what it was: no container, the
session falls back to the request's user.
"""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from private_gpt.chat.input_models import MessageInput
from private_gpt.components.chat.models.chat_config_models import (
    ResolvedChatRequest,
    ResolvedContextConfig,
)
from private_gpt.components.tools.processors.base import session_id_for
from private_gpt.server.chat.chat_models import ChatBody

_VALID_IDS = [
    "6f1c2f0e-8a57-4a52-9d0c-0d6f3b0e7a11",
    "v1.2",
    ".hidden",
    "...",
    "a b",
    " ",
    "sesión-ñ",
]


def _invalid_scope_message(container: str) -> str:
    return f"scope must be a single path segment without '..' or '/': {container!r}"


def _body(container: str) -> dict[str, Any]:
    return {
        "messages": [{"content": "use code execution", "role": "user"}],
        "tools": [
            {
                "name": "code_execution",
                "type": "code_execution_v1",
                "input_schema": {"type": "object", "properties": {}},
            }
        ],
        "container": container,
    }


def test_chat_body_refuses_a_dot_container() -> None:
    with pytest.raises(ValidationError) as excinfo:
        ChatBody(
            messages=[MessageInput(content="hello", role="user")],
            container=".",
        )

    errors = excinfo.value.errors()
    assert [error["loc"] for error in errors] == [("container",)]
    assert errors[0]["msg"] == f"Value error, {_invalid_scope_message('.')}"


@pytest.mark.parametrize("container", _VALID_IDS)
def test_chat_body_keeps_a_one_segment_container(container: str) -> None:
    body = ChatBody(
        messages=[MessageInput(content="hello", role="user")],
        container=container,
    )
    assert body.container == container


def test_an_empty_container_is_no_container() -> None:
    body = ChatBody(
        messages=[MessageInput(content="hello", role="user")],
        container="",
    )
    assert body.container == ""


@pytest.mark.parametrize(
    ("container", "user_id", "correlation_id", "expected"),
    [
        ("", "user-1", "corr-1", "user-1"),
        (None, "", "corr-1", "corr-1"),
        ("", "", "corr-1", "corr-1"),
    ],
)
def test_an_empty_id_never_becomes_the_session_id(
    container: str | None, user_id: str, correlation_id: str, expected: str
) -> None:
    request = ResolvedChatRequest(
        messages=[],
        context=ResolvedContextConfig(
            container=container, user_id=user_id, correlation_id=correlation_id
        ),
    )
    assert session_id_for(request) == expected


def test_every_id_empty_gives_a_fresh_session_id() -> None:
    request = ResolvedChatRequest(
        messages=[],
        context=ResolvedContextConfig(container="", user_id="", correlation_id=""),
    )
    session_id = session_id_for(request)
    assert session_id not in ("", ".")
    assert len(session_id) == 36


@pytest.mark.parametrize(
    "route", ["/v1/messages", "/v1/messages/async", "/v1/messages/validate"]
)
def test_messages_routes_answer_400_for_a_dot_container(
    test_client: TestClient, route: str
) -> None:
    response = test_client.post(route, json=_body("."))

    assert response.status_code == 400, response.text
    payload = response.json()
    assert payload["type"] == "error"
    assert payload["error"]["type"] == "invalid_request_error"
    assert payload["error"]["detail"]["code"] == "INVALID_REQUEST_ERROR"
    assert payload["exception"] == {
        "type": "InvalidRequest",
        "message": "Request validation failed",
    }
    assert payload["detail"] == [
        {
            "type": "value_error",
            "loc": "('body', 'container')",
            "msg": f"Value error, {_invalid_scope_message('.')}",
            "input": ".",
            "ctx": {"error": _invalid_scope_message(".")},
        }
    ]
