"""Gas-supply exposure layer.

The 2021 freeze hurt fertilizer plants mainly through gas supply: wellhead freeze-offs, pipeline
curtailments and force-majeure notices, and regional hub prices far above Henry Hub. A plant can be hit
without local snowfall, as LSB's El Dorado (Arkansas) plant shows.

Inputs are curated CSVs (templates in data/templates/):
  facility_gas_links.csv   facility_id, pipeline, hub, link_source_url, link_as_of
  pipeline_notices.csv     pipeline, notice_type, start, end, source_url
  hub_prices.csv           hub, date, price_usd_per_mmbtu, source_url

LEAKAGE RULE: link_as_of must predate the event, and notices/prices must be market-side records
(pipeline bulletin boards, price assessments). A company's own after-the-fact disclosure that "our
supplier declared force majeure" is an OUTCOME and belongs in the gold data, never in this screen.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

NOTICE_TYPES = {"force_majeure", "curtailment", "operational_flow_order", "critical_day"}


def _read(path: str | Path | None, columns: list[str]) -> pd.DataFrame:
    if path is None or not Path(path).exists():
        return pd.DataFrame(columns=columns)
    df = pd.read_csv(path, dtype=str)
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return df


def gas_exposure(facility_ids: list[str], links_csv, notices_csv, prices_csv, window_start: date,
                 window_end: date, spike_ratio: float = 5.0, baseline_days: int = 30) -> pd.DataFrame:
    links = _read(links_csv, ["facility_id", "pipeline", "hub", "link_source_url", "link_as_of"])
    notices = _read(notices_csv, ["pipeline", "notice_type", "start", "end", "source_url"])
    prices = _read(prices_csv, ["hub", "date", "price_usd_per_mmbtu", "source_url"])
    if not links.empty:
        late = pd.to_datetime(links["link_as_of"]).dt.date >= window_start
        if late.any():
            raise ValueError("facility_gas_links.csv has links dated on/after the event start (leakage)")
    if not notices.empty:
        bad = set(notices["notice_type"]) - NOTICE_TYPES
        if bad:
            raise ValueError(f"Unknown notice types {bad}; use {sorted(NOTICE_TYPES)}")
        notices["start"] = pd.to_datetime(notices["start"]).dt.date
        notices["end"] = pd.to_datetime(notices["end"]).dt.date
    if not prices.empty:
        prices["date"] = pd.to_datetime(prices["date"]).dt.date
        prices["price"] = pd.to_numeric(prices["price_usd_per_mmbtu"])

    rows = []
    for fid in facility_ids:
        mine = links[links["facility_id"] == fid]
        pipes, hubs = set(mine["pipeline"].dropna()), set(mine["hub"].dropna())
        hit_notices = notices[notices["pipeline"].isin(pipes) & (notices["start"] <= window_end) &
                              (notices["end"] >= window_start)] if not notices.empty else notices
        ratio = None
        if hubs and not prices.empty:
            ratios = []
            for hub in hubs:
                p = prices[prices["hub"] == hub]
                before = p[(p["date"] < window_start) &
                           (p["date"] >= window_start - pd.Timedelta(days=baseline_days))]["price"]
                during = p[(p["date"] >= window_start) & (p["date"] <= window_end)]["price"]
                if len(before) and len(during) and before.median() > 0:
                    ratios.append(float(during.max() / before.median()))
            ratio = max(ratios) if ratios else None
        rows.append({"facility_id": fid, "linked": bool(len(mine)), "pipelines": sorted(pipes),
                     "hubs": sorted(hubs), "notices": int(len(hit_notices)), "hub_spike_ratio": ratio,
                     "gas_exposed": bool(len(hit_notices)) or (ratio is not None and ratio >= spike_ratio)})
    return pd.DataFrame(rows)
