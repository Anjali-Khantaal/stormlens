"""Facility table from an EPA GHGRP (FLIGHT) export.

FLIGHT (https://ghgdata.epa.gov/ghgp/) lets you filter by reporting year, sector/subpart (e.g. Subpart G,
Ammonia Manufacturing) and export to Excel/CSV. Column names vary slightly between exports, so columns are
matched through aliases; anything missing fails loudly rather than silently.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ..config import FacilityFilter

ALIASES = {
    "facility_id": ["GHGRP ID", "FACILITY ID", "facility_id", "Facility Id"],
    "name": ["FACILITY NAME", "facility_name", "Facility Name", "name"],
    "latitude": ["LATITUDE", "latitude", "Latitude"],
    "longitude": ["LONGITUDE", "longitude", "Longitude"],
    "city": ["CITY NAME", "CITY", "city"],
    "county": ["COUNTY NAME", "COUNTY", "county"],
    "state": ["STATE", "state", "State"],
    "parents": ["PARENT COMPANIES", "PARENT COMPANY", "parent_companies", "parents"],
    "naics": ["PRIMARY NAICS CODE", "NAICS CODE", "naics", "primary_naics"],
    "subparts": ["SUBPARTS", "subparts"],
}
REQUIRED = ["facility_id", "name", "latitude", "longitude", "state", "parents"]


def _pick(columns: list[str], aliases: list[str]) -> str | None:
    lowered = {c.strip().lower(): c for c in columns}
    for a in aliases:
        if a.strip().lower() in lowered:
            return lowered[a.strip().lower()]
    return None


def load_facilities(path: str | Path, flt: FacilityFilter | None = None) -> pd.DataFrame:
    path = Path(path)
    raw = pd.read_excel(path) if path.suffix.lower() in (".xls", ".xlsx") else pd.read_csv(path, dtype=str)
    if raw.columns.str.contains("Unnamed").all():  # FLIGHT puts a title row above the header
        raw = pd.read_csv(path, dtype=str, skiprows=1) if path.suffix.lower() == ".csv" else raw
    mapping = {k: _pick(list(raw.columns), v) for k, v in ALIASES.items()}
    missing = [k for k in REQUIRED if mapping[k] is None]
    if missing:
        raise ValueError(f"{path.name}: cannot find columns for {missing}. Columns are {list(raw.columns)}")
    df = pd.DataFrame({k: raw[c] if c else None for k, c in mapping.items()})
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["facility_id"] = df["facility_id"].astype(str).str.strip()
    df = df.dropna(subset=["latitude", "longitude"])
    if flt:
        if flt.states:
            df = df[df["state"].isin(flt.states)]
        if flt.naics_prefixes and df["naics"].notna().any():
            df = df[df["naics"].fillna("").astype(str).str.startswith(tuple(flt.naics_prefixes))]
        if flt.subparts and df["subparts"].notna().any():
            pattern = r"(?:^|[,;\s])(?:" + "|".join(map(re.escape, flt.subparts)) + r")(?:$|[,;\s])"
            df = df[df["subparts"].fillna("").str.contains(pattern, regex=True)]
    df["parent_list"] = df["parents"].fillna("").map(parse_parents)
    return df.reset_index(drop=True)


def build_from_epa_datasets(summary_xlsx: str | Path, parents_xlsb: str | Path, year: int,
                            out_csv: str | Path) -> pd.DataFrame:
    """Combine EPA's 'Summary GHG Data <year>' workbook (sheet 'Direct Emitters': ids, coordinates, NAICS,
    subparts) with the 'Reported Parent Companies' workbook (owners and percent ownership for that year)
    into the facility CSV format read by load_facilities.

    Both files are published at https://www.epa.gov/ghgreporting/data-sets (and the archive page)."""
    raw = pd.read_excel(summary_xlsx, sheet_name="Direct Emitters", header=None, dtype=str)
    header_row = raw.index[raw.iloc[:, 0].astype(str).str.strip().eq("Facility Id")][0]
    df = raw.iloc[header_row + 1:].copy()
    df.columns = [str(c).strip() for c in raw.iloc[header_row]]
    df = df.dropna(subset=["Facility Id"])
    parents = pd.read_excel(parents_xlsb, sheet_name=str(year), engine="pyxlsb", dtype=str)
    parents["fid"] = pd.to_numeric(parents["GHGRP FACILITY ID"], errors="coerce").astype("Int64").astype(str)
    parents["pct"] = pd.to_numeric(parents["PARENT CO. PERCENT OWNERSHIP"], errors="coerce")
    owners = parents.groupby("fid").apply(
        lambda g: "; ".join(f"{n.strip()} ({p:g}%)" if pd.notna(p) else n.strip()
                            for n, p in zip(g["PARENT COMPANY NAME"], g["pct"]) if isinstance(n, str)),
        include_groups=False)
    fid = pd.to_numeric(df["Facility Id"], errors="coerce").astype("Int64").astype(str)
    out = pd.DataFrame({
        "GHGRP ID": fid, "FACILITY NAME": df["Facility Name"], "LATITUDE": df["Latitude"],
        "LONGITUDE": df["Longitude"], "CITY": df["City"], "COUNTY": df["County"], "STATE": df["State"],
        "PARENT COMPANIES": fid.map(owners).fillna(""), "PRIMARY NAICS CODE": df["Primary NAICS Code"],
        "SUBPARTS": df["Industry Type (subparts)"], "SOURCE": f"EPA GHGRP summary {year} + reported parent companies",
    })
    out.to_csv(out_csv, index=False)
    return out


def parse_parents(text: str) -> list[dict]:
    """'CF INDUSTRIES HOLDINGS INC (100%); KOCH ...' -> [{'name': ..., 'share': 100.0}, ...]"""
    out = []
    for part in re.split(r";|\n", text or ""):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"(.+?)\s*\((\d+(?:\.\d+)?)\s*%\)\s*$", part)
        out.append({"name": (m.group(1) if m else part).strip(), "share": float(m.group(2)) if m else None})
    return out
