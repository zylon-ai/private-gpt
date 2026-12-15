"""A rule that collapses the spaces at the end of a line must not take the
line ending with them: every line of the answer stays a line."""

from private_gpt.components.markdown.markdown_helper import MarkdownHelper


def test_spaces_after_a_number_keep_the_line_ending() -> None:
    assert MarkdownHelper.sanitize_markdown("Item 3.  \nnext\n") == "Item 3. \nnext\n"


def test_spaces_after_a_heading_marker_keep_the_line_ending() -> None:
    assert MarkdownHelper.sanitize_markdown("#  \nTitle\n") == "# \nTitle\n"


def test_spaces_after_a_list_marker_keep_the_line_ending() -> None:
    assert MarkdownHelper.sanitize_markdown("a -  \nb\n") == "a - \nb\n"


def test_a_windows_line_ending_is_kept_whole() -> None:
    assert (
        MarkdownHelper.sanitize_markdown("Item 3.  \r\nnext\r\n")
        == "Item 3. \r\nnext\r\n"
    )
