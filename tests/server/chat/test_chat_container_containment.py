"""A chat request's ``container`` is one path segment.

The container id is the sandbox session id: the mounters append it to the
session root and the Files API uses it as the session scope. A value such as
``../..`` is refused when the request arrives, with the rule and the message
the Files API gives for its ``scope_id``.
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

_TRAVERSING_IDS = ["../..", "..", "a/b", "../outside", "/etc", "a/../../b"]
_VALID_IDS = [
    "6f1c2f0e-8a57-4a52-9d0c-0d6f3b0e7a11",
    "v1.2",
    "..hidden",
    "a..b",
    "sesión-ñ",
]


def _invalid_scope_message(container: str) -> str:
    return f"scope must be a single path segment without '..' or '/': {container!r}"


def _body(container: str | None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "messages": [{"content": "use code execution", "role": "user"}],
        "tools": [
            {
                "name": "code_execution",
                "type": "code_execution_v1",
                "input_schema": {"type": "object", "properties": {}},
            }
        ],
    }
    if container is not None:
        body["container"] = container
    return body


@pytest.mark.parametrize("container", _TRAVERSING_IDS)
def test_chat_body_refuses_a_traversing_container(container: str) -> None:
    with pytest.raises(ValidationError) as excinfo:
        ChatBody(
            messages=[MessageInput(content="hello", role="user")],
            container=container,
        )

    errors = excinfo.value.errors()
    assert [error["loc"] for error in errors] == [("container",)]
    assert errors[0]["msg"] == f"Value error, {_invalid_scope_message(container)}"


@pytest.mark.parametrize("container", _VALID_IDS)
def test_chat_body_keeps_a_one_segment_container(container: str) -> None:
    body = ChatBody(
        messages=[MessageInput(content="hello", role="user")],
        container=container,
    )
    assert body.container == container


@pytest.mark.parametrize("container", [None, ""])
def test_chat_body_keeps_an_absent_container(container: str | None) -> None:
    body = ChatBody(
        messages=[MessageInput(content="hello", role="user")],
        container=container,
    )
    assert body.container == container

    # No container: the session falls back to the request's user.
    request = ResolvedChatRequest(
        messages=[],
        context=ResolvedContextConfig(container=body.container, user_id="user-1"),
    )
    assert session_id_for(request) == "user-1"


@pytest.mark.parametrize("container", _TRAVERSING_IDS)
@pytest.mark.parametrize(
    "route", ["/v1/messages", "/v1/messages/async", "/v1/messages/validate"]
)
def test_messages_routes_answer_400_for_a_traversing_container(
    test_client: TestClient, route: str, container: str
) -> None:
    response = test_client.post(route, json=_body(container))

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
            "msg": f"Value error, {_invalid_scope_message(container)}",
            "input": container,
            "ctx": {"error": _invalid_scope_message(container)},
        }
    ]
