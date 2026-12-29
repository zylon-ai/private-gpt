from private_gpt.components.readers.text.html_reader import HtmlReader


def test_html_reader_keeps_what_follows_a_link_that_the_parser_leaves_open() -> None:
    # BeautifulSoup's `html.parser` leaves `<link ... />` open when one before it
    # was written without the slash, and takes the rest of the page for its content
    # (the laws of boe.es). The same goes for `<meta>`.
    for tag in ("link", "meta"):
        html = f"""<html><head><title>Law</title><{tag} name="first"></head><body>
<h1>Law 1/2000</h1>
<{tag} name="second" />
<h2>Article 1</h2><p>The first article.</p>
<h2>Article 2</h2><p>The second article.</p>
</body></html>"""

        markdown = HtmlReader()._process_content(html)

        assert "# Law 1/2000" in markdown
        assert "The first article." in markdown
        assert "The second article." in markdown
        assert "second" not in markdown.replace("The second article.", "")
