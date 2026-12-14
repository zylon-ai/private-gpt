import pytest

from private_gpt.components.chat.models.chat_config_models import (
    ResolvedChatRequest,
    ResolvedContextConfig,
    ResolvedToolConfig,
    ToolSpec,
)
from private_gpt.components.tools.processors.anthropic_tool_translation_processor import (
    AnthropicToolTranslationProcessor,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_type",
    [
        "bash_20250124",
        "text_editor_20250124",
        "computer_20250124",
        "memory_20250124",
    ],
)
async def test_client_tool_translation_preserves_type_and_converges(
    tool_type: str,
) -> None:
    request = ResolvedChatRequest(
        messages=[],
        tool_config=ResolvedToolConfig(
            tools=[
                ToolSpec(
                    name=tool_type.rsplit("_", 1)[0],
                    type=tool_type,
                    input_schema=None,
                )
            ]
        ),
        context=ResolvedContextConfig(correlation_id="correlation-id"),
    )
    processor = AnthropicToolTranslationProcessor()

    assert await processor.intercept(request) is True
    assert request.tool_config.tools[0].type == tool_type
    assert request.tool_config.tools[0].description
    assert request.tool_config.tools[0].input_schema

    assert await processor.intercept(request) is False


@pytest.mark.asyncio
async def test_every_date_versioned_tool_is_translated_in_one_pass() -> None:
    # The pipeline runs each processor once per request, so one intercept
    # must translate every date-versioned tool, not only the first.
    request = ResolvedChatRequest(
        messages=[],
        tool_config=ResolvedToolConfig(
            tools=[
                ToolSpec(name="web_search", type="web_search_20250305"),
                ToolSpec(name="unknown", type="unknown_20250101"),
                ToolSpec(name="web_fetch", type="web_fetch_20250910"),
                ToolSpec(name="bash", type="bash_20250124", input_schema=None),
            ]
        ),
        context=ResolvedContextConfig(correlation_id="correlation-id"),
    )
    processor = AnthropicToolTranslationProcessor()

    assert await processor.intercept(request) is True

    tools = request.tool_config.tools
    assert [(tool.name, tool.type) for tool in tools] == [
        ("web_search", "web_search_v1"),
        ("web_fetch", "web_fetch_v1"),
        ("bash", "bash_20250124"),
    ]
    assert tools[2].input_schema
    assert await processor.intercept(request) is False


@pytest.mark.asyncio
async def test_client_tool_gets_canonical_schema_when_request_sent_none() -> None:
    # A request body that leaves out input_schema arrives with the request
    # model's default, an object schema without properties; the canonical
    # schema must replace it.
    request = ResolvedChatRequest(
        messages=[],
        tool_config=ResolvedToolConfig(
            tools=[
                ToolSpec(
                    name="bash",
                    type="bash_20250124",
                    input_schema={"type": "object", "properties": {}},
                )
            ]
        ),
        context=ResolvedContextConfig(correlation_id="correlation-id"),
    )

    assert await AnthropicToolTranslationProcessor().intercept(request) is True
    assert request.tool_config.tools[0].input_schema["properties"]
