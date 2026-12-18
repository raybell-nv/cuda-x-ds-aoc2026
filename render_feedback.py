# /// script
# requires-python = ">=3.10"
# dependencies = ["markdown-it-py==4.2.0"]
# ///
"""Refresh the embedded chart, library guide and feedback in the single-page report."""

import re
from pathlib import Path
from urllib.parse import urljoin

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parent
REPO = "https://github.com/raybell-nv/cuda-x-ds-aoc2026/blob/main/"
SITE = "https://raybell-nv.github.io/cuda-x-ds-aoc2026/"
START = "          <!-- Generated from feedback.md by render_feedback.py -->"
END = "          <!-- End feedback -->"


def render(markdown, *, guide=False):
    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    tokens = parser.parse(markdown)
    # Keep topic links stable when a heading is reworded.
    ids = (
        ("summary-title", "measured-days", "suggested-days", "library-guides")
        if guide
        else (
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
                if href.startswith(SITE + "#"):
                    child.attrSet("href", href[len(SITE) :])
                elif not href.startswith("#"):
                    child.attrSet("href", urljoin(REPO, href))
    return parser.renderer.render(tokens, parser.options, {})


def inline_svg(svg, prefix):
    """Keep Matplotlib's fragment identifiers local to each chart."""
    svg = svg[svg.index("<svg ") :].strip()
    svg = re.sub(
        r"\s*<metadata>.*?</metadata>|\s*<style.*?</style>", "", svg, flags=re.DOTALL
    )
    svg = re.sub(r"\s*<defs>\s*</defs>", "", svg)
    return re.sub(r'(id="|href="#|url\(#)', rf"\g<1>{prefix}-", svg)


def replace_block(page, start, end, content):
    before, rest = page.split(start)
    _, after = rest.split(end)
    return before + start + "\n" + content + end + after


def main():
    page = ROOT / "docs/index.html"
    original = page.read_text(encoding="utf-8")
    feedback = render((ROOT / "feedback.md").read_text(encoding="utf-8"))
    updated = replace_block(original, START, END, feedback)
    _, intro = (ROOT / "summary.md").read_text(encoding="utf-8").split("\n", 1)
    guide = render("# CUDA-X libraries for all 12 days\n" + intro, guide=True)
    updated = replace_block(
        updated, "<!-- Begin summary -->", "<!-- End summary -->", guide
    )
    chart = (ROOT / "docs/day-01-speedup.svg").read_text(encoding="utf-8")
    updated = replace_block(
        updated,
        "<!-- Begin chart -->",
        "<!-- End chart -->",
        inline_svg(chart, "overview") + "\n",
    )
    if updated != original:
        page.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    main()
