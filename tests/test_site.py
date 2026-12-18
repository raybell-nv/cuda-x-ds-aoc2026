"""Offline checks for the downloadable report and its previous URLs."""

import re
import unittest
from html.parser import HTMLParser
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"


class Page(HTMLParser):
    def __init__(self, filename):
        super().__init__()
        self.html = (DOCS / filename).read_text(encoding="utf-8")
        self.tags = []
        self.feed(self.html)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


class TestSite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = Page("index.html")
        cls.ids = [a["id"] for _, a in cls.page.tags if "id" in a]

    def test_unique_ids_and_fragment_targets(self):
        self.assertCountEqual(self.ids, set(self.ids))
        for tag, attrs in self.page.tags:
            if tag == "a" and "download" not in attrs:
                # A saved copy has no sibling report pages.
                self.assertRegex(attrs["href"], r"^(#|https?://)")
            for name in ("href", "xlink:href"):
                link = attrs.get(name, "")
                if link.startswith("#"):
                    self.assertIn(link[1:], self.ids)
            for name in ("aria-labelledby", "aria-describedby", "aria-controls"):
                for target in attrs.get(name, "").split():
                    self.assertIn(target, self.ids)

    def test_embedded_charts_and_assets(self):
        # Outbound links are fine. Rendering must work with only index.html.
        self.assertGreaterEqual(sum(t == "svg" for t, _ in self.page.tags), 3)
        for tag, attrs in self.page.tags:
            if tag == "a":
                continue
            for name in ("src", "srcset", "poster", "href", "xlink:href", "data"):
                if name in attrs:
                    self.assertTrue(attrs[name].startswith(("#", "data:")), attrs[name])
        self.assertNotIn("@import", self.page.html)
        for ref in re.findall(r"url\(([^)]+)\)", self.page.html):
            ref = ref.strip(" '\"")
            if not ref.startswith("data:"):
                self.assertTrue(ref.startswith("#"), ref)
                self.assertIn(ref[1:], self.ids)

    def test_previous_urls(self):
        for filename, target in (
            ("day-01.html", "day-01-arrays"),
            ("day-01-engines.html", "day-01-engines"),
            ("day-02.html", "day-02"),
        ):
            with self.subTest(filename=filename):
                self.assertIn(target, self.ids)
                old = Page(filename)
                url = f"./index.html#{target}"
                self.assertIn(url, [a["href"] for t, a in old.tags if t == "a"])
                refresh = [
                    a["content"]
                    for _, a in old.tags
                    if a.get("http-equiv") == "refresh"
                ]
                self.assertEqual(refresh, [f"0; url={url}"])
        self.assertIn("speedup", self.ids)
        self.assertIn("#speedup", Page("day-02.html").html)
