import asyncio
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from llama_index.core.base.llms.types import ChatMessage, MessageRole

from private_gpt.components.llm.custom.openailike import PatchedOpenAILikeLLM


def _llm() -> PatchedOpenAILikeLLM:
    return PatchedOpenAILikeLLM(
        model="mock",
        api_base="http://localhost:1/v1",
        api_key="test",
        reuse_client=False,
        is_chat_model=True,
    )


def test_one_async_client_per_running_loop() -> None:
    llm = _llm()

    async def two_clients() -> tuple[object, object]:
        return llm._get_aclient(), llm._get_aclient()

    first_a, first_b = asyncio.run(two_clients())
    second_a, _ = asyncio.run(two_clients())

    assert first_a is first_b
    assert second_a is not first_a


def test_fresh_async_client_outside_a_loop() -> None:
    llm = _llm()
    assert llm._get_aclient() is not llm._get_aclient()


class _FakeChatCompletions(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["content-length"]))
        message = {"role": "assistant", "content": "ok"}
        body = json.dumps(
            {
                "id": "c1",
                "object": "chat.completion",
                "created": 0,
                "model": "mock",
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            }
        ).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def api_base() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeChatCompletions)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    server.server_close()


def test_a_non_streaming_call_leaves_the_shared_client_open(api_base: str) -> None:
    """llama_index closes the client after each non-streaming call when
    reuse_client is False; the cached one must survive it (a TLDR condensation
    used to break every later chat of the worker)."""
    llm = PatchedOpenAILikeLLM(
        model="mock",
        api_base=api_base,
        api_key="test",
        reuse_client=False,
        is_chat_model=True,
        max_retries=0,
    )
    messages = [ChatMessage(role=MessageRole.USER, content="hi")]

    async def two_calls() -> tuple[str | None, str | None]:
        first = await llm.achat(messages)
        assert not llm._get_aclient().is_closed()
        second = await llm.achat(messages)
        return first.message.content, second.message.content

    assert asyncio.run(two_calls()) == ("ok", "ok")
