"""Minimal, testable SEC EDGAR client: fair-access headers, rate limiting, retries and an on-disk cache.

SEC asks automated clients to identify themselves (User-Agent with a contact email) and to stay under
10 requests per second. Set SEC_USER_AGENT="Your Name your@email".
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

SEC = "https://www.sec.gov"
DATA = "https://data.sec.gov"
EFTS = "https://efts.sec.gov/LATEST/search-index"


@dataclass
class FilingRef:
    cik: int
    accession: str
    form: str
    filed: date
    report_date: date | None
    primary_document: str

    @property
    def folder(self) -> str:
        return f"{SEC}/Archives/edgar/data/{self.cik}/{self.accession.replace('-', '')}"

    @property
    def index_url(self) -> str:
        return f"{self.folder}/{self.accession}-index.htm"


@dataclass
class FilingDocument:
    filing: FilingRef
    name: str
    doc_type: str  # e.g. 10-Q, EX-99.1
    url: str


class EdgarClient:
    def __init__(self, user_agent: str | None = None, cache_dir: str | Path = ".cache/edgar",
                 max_per_second: float = 8.0, transport: httpx.BaseTransport | None = None):
        agent = user_agent or os.getenv("SEC_USER_AGENT")
        if not agent or "@" not in agent:
            raise ValueError("Set SEC_USER_AGENT to 'Your Name your@email' (SEC fair-access policy).")
        self.client = httpx.Client(headers={"User-Agent": agent, "Accept-Encoding": "gzip, deflate"},
                                   timeout=60, transport=transport, follow_redirects=True)
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.interval = 1.0 / max_per_second
        self._last = 0.0

    # -- transport ---------------------------------------------------------
    def _cached(self, url: str) -> Path:
        return self.cache / hashlib.sha256(url.encode()).hexdigest()

    def get(self, url: str, params: dict | None = None) -> bytes:
        full = str(httpx.URL(url, params=params)) if params else url
        path = self._cached(full)
        if path.exists():
            return path.read_bytes()
        for attempt in range(5):
            wait = self.interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            response = self.client.get(full)
            if response.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(30, 2 ** attempt))
                continue
            response.raise_for_status()
            path.write_bytes(response.content)
            return response.content
        raise RuntimeError(f"EDGAR kept refusing {full}")

    def get_json(self, url: str, params: dict | None = None) -> dict:
        return json.loads(self.get(url, params))

    # -- endpoints ---------------------------------------------------------
    def company_tickers(self) -> list[dict]:
        data = self.get_json(f"{SEC}/files/company_tickers.json")
        return [{"cik": int(v["cik_str"]), "ticker": v["ticker"], "title": v["title"]} for v in data.values()]

    def filings(self, cik: int, forms: list[str], start: date, end: date) -> list[FilingRef]:
        root = self.get_json(f"{DATA}/submissions/CIK{cik:010d}.json")
        tables = [root["filings"]["recent"]]
        for extra in root["filings"].get("files", []):
            tables.append(self.get_json(f"{DATA}/submissions/{extra['name']}"))
        out = []
        for t in tables:
            for i, form in enumerate(t["form"]):
                filed = date.fromisoformat(t["filingDate"][i])
                if form not in forms or not (start <= filed <= end):
                    continue
                rd = t.get("reportDate", [""] * len(t["form"]))[i]
                out.append(FilingRef(cik, t["accessionNumber"][i], form, filed,
                                     date.fromisoformat(rd) if rd else None, t["primaryDocument"][i]))
        return sorted(out, key=lambda f: (f.filed, f.accession))

    def documents(self, filing: FilingRef) -> list[FilingDocument]:
        """Primary document plus EX-99.x exhibits, using the typed table on the filing index page."""
        html = self.get(filing.index_url).decode("utf-8", "replace")
        return parse_filing_index(html, filing)

    def text(self, url: str) -> str:
        return self.get(url).decode("utf-8", "replace")

    def full_text_search(self, phrase: str, start: date, end: date, forms: list[str] | None = None,
                         pages: int = 5) -> list[dict]:
        """EDGAR full-text search. Used for company discovery and as a retrieval baseline."""
        hits = []
        for page in range(pages):
            params = {"q": f'"{phrase}"', "dateRange": "custom", "startdt": start.isoformat(),
                      "enddt": end.isoformat(), "from": page * 100}
            if forms:
                params["forms"] = ",".join(forms)
            data = self.get_json(EFTS, params)
            batch = data.get("hits", {}).get("hits", [])
            for h in batch:
                src = h.get("_source", {})
                hits.append({"accession": src.get("adsh") or h.get("_id", ":").split(":")[0],
                             "file": h.get("_id", ":").split(":")[-1], "form": src.get("form"),
                             "filed": src.get("file_date"), "ciks": [int(c) for c in src.get("ciks", [])],
                             "names": src.get("display_names", [])})
            if len(batch) < 100:
                break
        return hits


def parse_filing_index(html: str, filing: FilingRef) -> list[FilingDocument]:
    soup = BeautifulSoup(html, "lxml")
    docs = []
    for row in soup.select("table.tableFile tr"):
        cells = row.find_all("td")
        if len(cells) < 4:
            continue
        link = cells[2].find("a")
        doc_type = cells[3].get_text(strip=True).upper()
        if not link or not link.get("href", "").lower().endswith((".htm", ".html", ".txt")):
            continue
        name = link.get_text(strip=True) or link["href"].rsplit("/", 1)[-1]
        if doc_type == filing.form.upper() or re.match(r"EX-99(\.\d+)?$", doc_type):
            href = link["href"]
            if href.startswith("/ix?doc="):  # inline-XBRL viewer link -> raw document
                href = href[len("/ix?doc="):]
            url = href if href.startswith("http") else f"{SEC}{href}" if href.startswith("/") else \
                f"{filing.folder}/{href}"
            docs.append(FilingDocument(filing, name, doc_type, url))
    return docs
