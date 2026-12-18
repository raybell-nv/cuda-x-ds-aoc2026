# /// script
# requires-python = ">=3.10"
# dependencies = ["markdown-it-py==4.2.0"]
# ///
"""Render feedback.md into the static GitHub Pages homepage."""

from pathlib import Path
from urllib.parse import urljoin

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parent
REPO = "https://github.com/raybell-nv/cuda-x-ds-aoc2026/blob/main/"
START = "          <!-- Generated from feedback.md by render_feedback.py -->"
END = "          <!-- End feedback -->"


def render(markdown):
    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    tokens = parser.parse(markdown)
    # Keep topic links stable when a heading is reworded.
    ids = (
        "feedback-title",
        "day-1",
        "cudf",
        "cupy",
        "transfers",
        "polars",
        "sirius",
        "reproduce",
        "day-2",
        "day-2-pinned",
        "day-2-graphs",
        "day-2-cudf",
        "day-2-search",
        "day-2-reproduce",
    )
    headings = [token for token in tokens if token.type == "heading_open"]
    for heading, anchor in zip(headings, ids, strict=True):
        heading.attrSet("id", anchor)

    for token in tokens:
        if token.type in ("heading_open", "heading_close"):
            token.tag = {"h1": "h2", "h2": "h3", "h3": "h4"}[token.tag]
        elif token.type == "th_open":
            token.attrSet("scope", "col")
        for child in token.children or []:
            if child.type == "link_open":
                # Only docs/ is served by Pages. Link to files in the public repo.
                href = child.attrs["href"]
                if not href.startswith("#"):
                    child.attrSet("href", urljoin(REPO, href))
    return parser.renderer.render(tokens, parser.options, {})


def main():
    page = ROOT / "docs/index.html"
    original = page.read_text(encoding="utf-8")
    before, rest = original.split(START)
    _, after = rest.split(END)
    body = render((ROOT / "feedback.md").read_text(encoding="utf-8"))
    updated = before + START + "\n" + body + END + after
    if updated != original:
        page.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    main()
