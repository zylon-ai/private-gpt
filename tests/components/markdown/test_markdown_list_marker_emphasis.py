"""A `*` followed by a space opens no italic, and one after a space closes
none: a `* ` list marker keeps its place and the item's own emphasis goes."""

from private_gpt.components.markdown.markdown_helper import MarkdownHelper


def test_a_star_list_marker_is_not_an_italic_delimiter() -> None:
    assert (
        MarkdownHelper.sanitize_markdown("* Use *italic* text\n")
        == "* Use italic text\n"
    )


def test_spaced_stars_are_not_italic() -> None:
    assert MarkdownHelper.sanitize_markdown("a * b * c\n") == "a * b * c\n"
