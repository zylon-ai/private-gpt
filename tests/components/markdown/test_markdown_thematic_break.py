"""A thematic break (three or more `-`, `*` or `_`, maybe spaced) is kept as
written, not taken for doubled list markers or emphasis."""

import pytest

from private_gpt.components.markdown.markdown_helper import MarkdownHelper


@pytest.mark.parametrize(
    "markdown",
    ["---\nNext\n", "***\nafter\n", "- - -\n", "* * *\n", "  ___\n", "Title\n----\n"],
)
def test_a_thematic_break_is_kept(markdown: str) -> None:
    assert MarkdownHelper.sanitize_markdown(markdown) == markdown


def test_a_doubled_list_marker_is_still_merged() -> None:
    assert MarkdownHelper.sanitize_markdown("- - item\n") == "- item\n"
