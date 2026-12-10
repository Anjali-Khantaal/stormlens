"""Turn filing HTML into section-tagged paragraphs.

Paragraph text is the unit of annotation; evidence offsets are relative to the paragraph text, so a
passage can be shown, annotated and checked on its own.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup, NavigableString, Tag

from .text import normalize

BLOCKS = {"p", "div", "li", "td", "th", "h1", "h2", "h3", "h4", "h5", "h6", "font", "span"}
LEAF_CONTAINERS = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6"}

SECTION_PATTERNS = [
    ("risk_factors", r"^item\s*1a\.?\s*risk\s+factors"),
    ("mdna", r"^item\s*[27]\.?\s*management'?s\s+discussion"),
    ("market_risk", r"^item\s*(3|7a)\.?\s*quantitative\s+and\s+qualitative"),
    ("financial_statements", r"^item\s*[18]\.?\s*financial\s+statements"),
    ("notes", r"^notes?\s+to\s+(the\s+)?(unaudited\s+)?(condensed\s+)?consolidated\s+financial\s+statements"),
    ("legal", r"^item\s*[13]\.?\s*legal\s+proceedings"),
    ("item_2_02", r"^item\s*2\.02"),
    ("item_7_01", r"^item\s*7\.01"),
    ("item_8_01", r"^item\s*8\.01"),
]


@dataclass
class Paragraph:
    index: int
    text: str
    section: str
    is_table: bool
    words: int


def _clean_soup(html: str) -> BeautifulSoup:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "head", "title", "meta"]):
        tag.decompose()
    for tag in soup.find_all(re.compile(r"^ix:(header|hidden)$")):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        tag.decompose()
    return soup


def _section_for(text: str, current: str) -> str:
    probe = normalize(text).lower().strip(" .:")
    if len(probe) > 140:
        return current
    for name, pattern in SECTION_PATTERNS:
        if re.search(pattern, probe):
            return name
    return current


def _is_leaf(tag: Tag) -> bool:
    return not any(isinstance(c, Tag) and c.name in LEAF_CONTAINERS | {"table"} for c in tag.descendants)


def paragraphs(html: str) -> list[Paragraph]:
    soup = _clean_soup(html)
    body = soup.body or soup
    out: list[Paragraph] = []
    section = "body"
    seen_tables: set[int] = set()

    def emit(text: str, is_table: bool):
        nonlocal section
        text = normalize(text)
        if not text:
            return
        section = _section_for(text, section)
        out.append(Paragraph(len(out), text, section, is_table, len(text.split())))

    for el in body.descendants:
        if not isinstance(el, Tag):
            continue
        if el.name == "table":
            if id(el) in seen_tables or el.find_parent("table") is not None:
                continue
            seen_tables.add(id(el))
            rows = []
            for tr in el.find_all("tr"):
                cells = [normalize(td.get_text(" ")) for td in tr.find_all(["td", "th"])]
                cells = [c for c in cells if c and c not in {"$", "%", ")"}]
                if cells:
                    rows.append(" | ".join(cells))
            # A one-cell "table" is usually layout; treat as prose.
            if len(rows) == 1 and " | " not in rows[0]:
                emit(rows[0], False)
            else:
                for r in rows:
                    emit(r, True)
            continue
        if el.find_parent("table") is not None:
            continue
        if el.name in LEAF_CONTAINERS and _is_leaf(el):
            emit(el.get_text(" "), False)
        elif el.name in LEAF_CONTAINERS:
            # text sitting directly in a container that also holds blocks
            direct = " ".join(str(c) for c in el.children if isinstance(c, NavigableString)).strip()
            if direct and len(direct.split()) >= 4:
                emit(direct, False)
    return out
