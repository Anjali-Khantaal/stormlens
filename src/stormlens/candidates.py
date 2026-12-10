"""Collect filings for watchlist and control issuers, split them into paragraphs and assign proxy strata.

Proxy strata come from simple lexical rules and are used ONLY to balance the sample. They are never
ground truth; the human labels decide what each passage is.
"""
from __future__ import annotations

import hashlib
import re
from datetime import date

import pandas as pd

from .config import EventConfig
from .edgar import EdgarClient
from .sections import paragraphs
from .text import normalize

IMPACT_CUES = r"\b(curtail\w*|outage\w*|shut\s*-?\s*down\w*|shutdowns?|idl(e|ed|ing)|downtime|lost\s+production|" \
              r"reduced\s+production|lower\s+production|force\s+majeure|repair\w*|damage\w*|insurance|" \
              r"net\s+settle\w*|settlement\w*|gain\s+on|loss\s+on|disrupt\w*|restrict\w*|curtailment|" \
              r"taken\s+out\s+of\s+service|restart\w*|freeze[- ]offs?)\b"
PRICE_CUES = r"\b(henry\s+hub|per\s+mmbtu|/mmbtu|spot\s+price|benchmark|index\s+price|market\s+price|" \
             r"daily\s+closing\s+price|average\s+daily\s+market\s+price)\b"
RISK_CUES = r"\b(may|could|might|risks?|uncertaint\w*|no\s+assurance|forward[- ]looking)\b"
OFFSET_CUES = r"\b(partially|partly)\s+offset\b|\boffset\s+by\b"
WEATHER_WORDS = r"\b(storm\w*|winter|cold|weather|freez\w*|hurricane\w*|flood\w*|snow\w*|ice|polar|arctic|" \
                r"tropical|heat\s*wave)\b"


def event_regex(cfg: EventConfig) -> re.Pattern:
    names = [re.escape(n) for n in cfg.names]
    month = cfg.window_start.strftime("%B")
    dated = rf"{month}\s+(of\s+)?{cfg.window_start.year}|{month}\s+\d{{1,2}},?\s+{cfg.window_start.year}"
    return re.compile(r"\b(" + "|".join(names) + "|" + dated + r")\b", re.I)


def name_regex(cfg: EventConfig) -> re.Pattern:
    """The event's names and descriptions only (no bare dates)."""
    return re.compile(r"\b(" + "|".join(re.escape(n) for n in cfg.names) + r")\b", re.I)


def other_period_regex(cfg: EventConfig) -> re.Pattern:
    years = [str(y) for y in range(cfg.window_start.year - 6, cfg.window_start.year)]
    return re.compile(r"\b(hurricanes?\s+[A-Z][a-z]+|(?:" + "|".join(years) + r"))\b")


def proxy_stratum(text: str, section: str, cfg: EventConfig, ev: re.Pattern, other: re.Pattern) -> str:
    has_event = bool(ev.search(text))
    named = bool(name_regex(cfg).search(text))
    # Every paragraph that names or describes the event is a candidate, whatever verbs it uses
    # ("negatively impacted shipments", "was not materially impacted"). Two exceptions keep the
    # hard negatives: storm-driven market prices, and boilerplate in the risk-factor section.
    if named:
        if re.search(PRICE_CUES, text, re.I) and not re.search(IMPACT_CUES, text, re.I):
            return "hn_market_price"
        if section == "risk_factors":
            return "hn_generic_risk"
        return "likely_impact"
    weather = bool(re.search(WEATHER_WORDS, text, re.I))
    impact = bool(re.search(IMPACT_CUES, text, re.I))
    # a date alone ("February 2021") is not enough: it also matches tax, legal and financing text
    if impact and weather and section != "risk_factors" and (has_event or re.search(
            r"\b(plants?|facilit\w+|complex\w*|operations?|production|supply|deliver\w*)\b", text, re.I)):
        return "likely_impact"
    if re.search(PRICE_CUES, text, re.I):
        return "hn_market_price"
    if weather and (section == "risk_factors" or re.search(RISK_CUES, text, re.I)):
        return "hn_generic_risk"
    if weather and other.search(text) and not has_event:
        return "hn_other_period"
    if re.search(OFFSET_CUES, text, re.I):
        return "hn_unrelated_offset"
    return "background"


def passage_id(cik: int, accession: str, doc: str, index: int, text: str) -> str:
    h = hashlib.sha256(f"{cik}|{accession}|{doc}|{index}|{normalize(text)}".encode()).hexdigest()[:12]
    return f"{cik}-{h}"


def collect_pool(cfg: EventConfig, issuers: pd.DataFrame, client: EdgarClient) -> pd.DataFrame:
    """issuers: columns cik, issuer, screen_group ('watchlist' or 'control')."""
    ev, other = event_regex(cfg), other_period_regex(cfg)
    rows = []
    for iss in issuers.itertuples():
        for filing in client.filings(int(iss.cik), cfg.forms, cfg.disclosure_start, cfg.disclosure_end):
            for doc in client.documents(filing):
                html = client.text(doc.url)
                rows.extend(_rows_for_document(cfg, iss, filing, doc, html, ev, other))
    return pd.DataFrame(rows)


def _rows_for_document(cfg, iss, filing, doc, html, ev, other) -> list[dict]:
    out, seen = [], set()
    for p in paragraphs(html):
        if p.is_table or not (cfg.sampling.min_words <= p.words <= cfg.sampling.max_words):
            continue
        if not re.search(r"[.!?][\"”')]?$", p.text):
            continue
        key = normalize(p.text).lower()
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "passage_id": passage_id(int(iss.cik), filing.accession, doc.name, p.index, p.text),
            "event_id": cfg.event_id, "cik": int(iss.cik), "issuer": iss.issuer,
            "screen_group": iss.screen_group, "accession": filing.accession, "form": filing.form,
            "doc_type": doc.doc_type, "document": doc.name, "url": doc.url,
            "filed": filing.filed, "report_date": filing.report_date, "section": p.section,
            "paragraph_index": p.index, "words": p.words, "text": p.text,
            "stratum": proxy_stratum(p.text, p.section, cfg, ev, other),
        })
    return out


def pool_from_documents(cfg: EventConfig, docs: list[dict]) -> pd.DataFrame:
    """Offline path: docs = [{cik, issuer, screen_group, accession, form, doc_type, document, url, filed,
    report_date, html}]. Used for user-supplied transcripts/HTML and in tests."""
    from types import SimpleNamespace
    ev, other = event_regex(cfg), other_period_regex(cfg)
    rows = []
    for d in docs:
        iss = SimpleNamespace(cik=d["cik"], issuer=d["issuer"], screen_group=d.get("screen_group", "watchlist"))
        filing = SimpleNamespace(accession=d["accession"], form=d["form"], filed=d["filed"],
                                 report_date=d.get("report_date"))
        doc = SimpleNamespace(name=d["document"], doc_type=d["doc_type"], url=d.get("url", ""))
        rows.extend(_rows_for_document(cfg, iss, filing, doc, d["html"], ev, other))
    return pd.DataFrame(rows)


def as_date(x) -> date | None:
    return None if x is None or (isinstance(x, float) and pd.isna(x)) else pd.Timestamp(x).date()
