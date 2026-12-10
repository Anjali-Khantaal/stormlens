"""Text utilities: offset-preserving normalization, quote resolution and number parsing."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

_EQUIV = {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-",
          " ": " ", " ": " ", " ": " "}


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Lower-noise copy of text (folded quotes, collapsed whitespace) plus a map to original offsets."""
    out: list[str] = []
    index: list[int] = []
    previous_space = True
    for i, ch in enumerate(text):
        ch = _EQUIV.get(ch, ch)
        ch = unicodedata.normalize("NFKC", ch)
        if not ch:
            continue
        if ch.isspace():
            if previous_space:
                continue
            ch = " "
            previous_space = True
        else:
            previous_space = False
        for c in ch:
            out.append(c)
            index.append(i)
    while out and out[-1] == " ":
        out.pop()
        index.pop()
    return "".join(out), index


def normalize(text: str) -> str:
    return normalize_with_map(text)[0]


def locate(quote: str, text: str) -> tuple[int, int] | None:
    """Find a quote in text tolerant to whitespace and typographic quotes. Returns original offsets."""
    q = normalize(quote).strip()
    if not q:
        return None
    hay, index = normalize_with_map(text)
    pos = hay.find(q)
    if pos < 0:
        pos = hay.lower().find(q.lower())
        if pos < 0:
            return None
    start = index[pos]
    end = index[pos + len(q) - 1] + 1
    return start, end


def span_iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union else 0.0


def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return min(a[1], b[1]) > max(a[0], b[0])


# ---------------------------------------------------------------------------
# Quantities
# ---------------------------------------------------------------------------

_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fourteen": 14, "fifteen": 15, "thirty": 30}
_SCALE = {"thousand": Decimal(1_000), "million": Decimal(1_000_000), "billion": Decimal(1_000_000_000),
          "k": Decimal(1_000), "m": Decimal(1_000_000), "mm": Decimal(1_000_000), "bn": Decimal(1_000_000_000)}
_NUM = r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"


@dataclass(frozen=True)
class Quantity:
    value: Decimal
    unit: str
    start: int
    end: int


def _dec(s: str) -> Decimal | None:
    try:
        return Decimal(s.replace(",", ""))
    except InvalidOperation:
        return None


def parse_quantities(text: str) -> list[Quantity]:
    """Extract normalized quantities in the codebook's units: USDm, USD_per_MMBtu, MMBtu, tons, metric_tonnes,
    percent, days. Deliberately conservative; used to verify, not to extract."""
    found: list[Quantity] = []
    money = re.compile(r"\$\s?" + _NUM + r"(?:\s*(thousand|million|billion|bn|mm|m|k)\b)?(\s*(?:per|/)\s*MMBtu)?",
                       re.I)
    for m in money.finditer(text):
        v = _dec(m.group(1))
        if v is None:
            continue
        if m.group(3):
            found.append(Quantity(v, "USD_per_MMBtu", m.start(), m.end()))
            continue
        scale = _SCALE.get((m.group(2) or "").lower(), Decimal(1))
        found.append(Quantity((v * scale / Decimal(1_000_000)).normalize(), "USDm", m.start(), m.end()))
    mass = re.compile(_NUM + r"\s*(thousand|million)?\s*(?:short\s+)?(metric\s+tons|tonnes|tons|tonnes)\b", re.I)
    for m in mass.finditer(text):
        v = _dec(m.group(1))
        if v is None:
            continue
        scale = _SCALE.get((m.group(2) or "").lower(), Decimal(1))
        unit = "metric_tonnes" if ("metric" in m.group(3).lower() or "tonne" in m.group(3).lower()) else "tons"
        found.append(Quantity((v * scale).normalize(), unit, m.start(), m.end()))
    for m in re.finditer(_NUM + r"\s*(thousand|million|billion)?\s*MMBtus?\b", text, re.I):
        v = _dec(m.group(1))
        if v is not None:
            scale = _SCALE.get((m.group(2) or "").lower(), Decimal(1))
            found.append(Quantity((v * scale).normalize(), "MMBtu", m.start(), m.end()))
    for m in re.finditer(_NUM + r"\s*(%|percent\b)", text, re.I):
        v = _dec(m.group(1))
        if v is not None:
            found.append(Quantity(v.normalize(), "percent", m.start(), m.end()))
    words = "|".join(_WORDS)
    for m in re.finditer(r"\b(" + words + r"|\d+)\s*(?:\(\d+\)\s*)?(?:full\s+)?days?\b", text, re.I):
        token = m.group(1).lower()
        v = Decimal(_WORDS[token]) if token in _WORDS else _dec(token)
        if v is not None:
            found.append(Quantity(v, "days", m.start(), m.end()))
    return found


def supports(value: Decimal | float | None, unit: str | None, text: str, rel_tol: float = 0.005) -> bool:
    """True when the passage text contains the given normalized quantity."""
    if value is None or unit is None:
        return True
    target = Decimal(str(value))
    for q in parse_quantities(text):
        if q.unit != unit:
            continue
        if target == 0:
            if q.value == 0:
                return True
            continue
        if abs(q.value - target) <= abs(target) * Decimal(str(rel_tol)):
            return True
    return False


def mask_numbers(text: str) -> str:
    """Digit masking used by the memorization probe."""
    return re.sub(r"\d+(?:[,.]\d+)*", "[N]", text)
