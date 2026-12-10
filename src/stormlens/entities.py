"""Facility parent company -> SEC filer (CIK) resolution.

Ownership names in facility registries rarely match SEC registrant names exactly ("CF INDUSTRIES
HOLDINGS INC" vs "CF Industries Holdings, Inc."), some owners are private (no filings) and some sites are
joint ventures. Resolution is therefore explicit: manual overrides first, then normalized exact match,
then fuzzy match above a threshold, with the method and score recorded. Unresolved names are reported.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import yaml
from rapidfuzz import fuzz, process

SUFFIXES = r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|lp|l\.p|plc|holdings?|group|" \
           r"partners|the|sa|ag|nv|se)\b"


def norm_name(name: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", name.lower().replace("&", " and "))
    s = re.sub(SUFFIXES, " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_overrides(path: str | Path | None) -> dict[str, dict]:
    """YAML: {"KOCH INDUSTRIES INC": {"cik": null, "status": "private"}, "Coffeyville Resources": {"cik": 1425292}}"""
    if not path or not Path(path).exists():
        return {}
    data = yaml.safe_load(Path(path).read_text()) or {}
    return {norm_name(k): v for k, v in data.items()}


def resolve(names: list[str], tickers: list[dict], overrides: dict[str, dict] | None = None,
            threshold: float = 92.0) -> pd.DataFrame:
    overrides = overrides or {}
    index = {}
    for t in tickers:
        index.setdefault(norm_name(t["title"]), t)
    keys = list(index)
    rows = []
    for name in sorted(set(names)):
        n = norm_name(name)
        if n in overrides:
            o = overrides[n]
            rows.append({"parent": name, "cik": o.get("cik"), "issuer": o.get("issuer") or name,
                         "method": "override", "score": 100.0, "status": o.get("status", "resolved")})
        elif n in index:
            t = index[n]
            rows.append({"parent": name, "cik": t["cik"], "issuer": t["title"], "method": "exact",
                         "score": 100.0, "status": "resolved"})
        else:
            best = process.extractOne(n, keys, scorer=fuzz.token_sort_ratio) if keys else None
            if best and best[1] >= threshold:
                t = index[best[0]]
                rows.append({"parent": name, "cik": t["cik"], "issuer": t["title"], "method": "fuzzy",
                             "score": float(best[1]), "status": "resolved"})
            else:
                rows.append({"parent": name, "cik": None, "issuer": None, "method": "none",
                             "score": float(best[1]) if best else 0.0, "status": "unresolved"})
    return pd.DataFrame(rows)


def attach_issuers(facilities: pd.DataFrame, resolved: pd.DataFrame, min_share: float = 50.0) -> pd.DataFrame:
    """Assign each facility to its controlling SEC filer (largest resolved parent with share >= min_share,
    or a sole parent with unknown share). Joint ventures below the threshold stay unassigned."""
    lookup = resolved.set_index("parent").to_dict("index")
    ciks, names, notes = [], [], []
    for parents in facilities["parent_list"]:
        best = None
        for p in parents:
            r = lookup.get(p["name"])
            if not r or r.get("cik") is None or pd.isna(r.get("cik")):
                continue
            share = p["share"] if p["share"] is not None else (100.0 if len(parents) == 1 else None)
            if share is not None and share >= min_share and (best is None or share > best[0]):
                best = (share, int(r["cik"]), r["issuer"])
        ciks.append(best[1] if best else None)
        names.append(best[2] if best else None)
        notes.append("" if best else "no controlling SEC filer (private, JV below threshold, or unresolved)")
    out = facilities.copy()
    out["issuer_cik"], out["issuer"], out["issuer_note"] = ciks, names, notes
    return out
