"""The website (site/index.html), checked against the README and the code.

Every number on the page has to appear in the README, which the other tests
tie to the code. The five rows at the top, marked with data-test-* attributes,
have to be the dataset's own and come out of the vote as shown, in the
unperturbed run and in every one of the stability runs, and every file the
page links to has to exist.
"""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest

import clarity_engine as ce
from embeddings import embed

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
PAGE = (SITE / "index.html").read_text(encoding="utf-8")
FIGURES = "visuals"  # copied next to the page when it is published (pages.yml)
SOURCES = ["README.md"]  # where the page's numbers may come from

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source",
        "track", "wbr"}


class Page(HTMLParser):
    """The page's visible text, minus the elements marked data-test-*, which the
    exhibit tests check exactly, and its links to local files."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.text: list[str] = []
        self.links: list[str] = []
        self._open: list[str] = []
        self._skip_below: int | None = None

    def _link(self, attrs) -> None:
        for key, value in attrs:
            if key in ("href", "src") and value and not re.match(r"[a-z]+:|#|//", value):
                self.links.append(value)

    def handle_starttag(self, tag, attrs) -> None:
        self._link(attrs)
        if tag in VOID:
            return
        self._open.append(tag)
        marked = any(key.startswith("data-test") for key, _ in attrs)
        if self._skip_below is None and (marked or tag in ("script", "style")):
            self._skip_below = len(self._open)

    def handle_startendtag(self, tag, attrs) -> None:
        self._link(attrs)

    def handle_endtag(self, tag) -> None:
        if tag not in self._open:
            return
        while self._open:
            top = self._open.pop()
            if self._skip_below is not None and len(self._open) < self._skip_below:
                self._skip_below = None
            if top == tag:
                break

    def handle_data(self, data) -> None:
        if self._skip_below is None:
            self.text.append(data)


@pytest.fixture(scope="module")
def page() -> Page:
    p = Page()
    p.feed(PAGE)
    return p


def text_of(fragment: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", fragment))


def test_every_number_on_the_page_is_in_the_readme(page: Page) -> None:
    allowed: set[str] = set()
    for name in SOURCES:
        allowed |= set(NUMBER.findall((ROOT / name).read_text(encoding="utf-8")))
    shown = set(NUMBER.findall(" ".join(page.text)))
    assert sorted(shown - allowed) == []


def test_every_local_link_resolves(page: Page) -> None:
    assert page.links
    for ref in page.links:
        path = ref.split("#")[0].split("?")[0]
        if path:
            target = ROOT / path if path.startswith(FIGURES + "/") else SITE / path
            assert target.is_file(), ref


def test_the_link_preview_image_is_the_size_platforms_expect() -> None:
    from PIL import Image

    with Image.open(SITE / "og.png") as im:
        assert im.size == (1200, 630)


# The ledger: one <tr data-row="i"> per row, cells message / given / voted /
# outcome. A label inside <s> is shown as wrong.
ROWS = [(int(i), re.findall(r"<td[^>]*>(.*?)</td>", body, re.S))
        for i, body in re.findall(r'<tr data-row="(\d+)"[^>]*>(.*?)</tr>', PAGE, re.S)]


def label(cell: str) -> str:
    return text_of(cell).removesuffix(" (wrong)")


def test_the_rows_are_the_dataset_s() -> None:
    texts, true_y, obs_y, _ = ce.build_dataset()
    assert len(ROWS) == 5
    for i, (message, given, _, _) in ROWS:
        assert text_of(message).strip("“”") == texts[i]
        assert label(given) == ce.INTENTS[obs_y[i]]
        assert ("<s>" in given) == (obs_y[i] != true_y[i])


@pytest.mark.model
def test_the_vote_comes_out_as_shown_in_every_run() -> None:
    texts, true_y, obs_y, _ = ce.build_dataset()
    base = embed(texts)
    runs = [base]
    for t in range(ce.STABILITY_TRIALS):  # the same nudges as ce.stability()
        e = (base + np.random.default_rng(1000 + t).normal(scale=1e-6, size=base.shape))
        e = e.astype(np.float32)
        runs.append(e / np.linalg.norm(e, axis=1, keepdims=True))
    for e in runs:
        corrected, _, _ = ce.semantic_consensus(e, obs_y, k=15)
        for i, (_, _, voted, outcome) in ROWS:
            assert label(voted) == ce.INTENTS[corrected[i]]
            assert ("<s>" in voted) == (corrected[i] != true_y[i])
            assert text_of(outcome) == ("fixed" if corrected[i] == true_y[i] else "broken")
