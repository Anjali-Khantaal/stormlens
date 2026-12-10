"""Observed hazard at each facility from nearby GHCN-Daily weather stations (NOAA NCEI).

Instead of "the state had snowfall in one bulletin", each facility gets a measured severity over the
event window: e.g. the number of days with a minimum temperature at or below -12 C at the nearest
stations. Station metadata and daily values come from NCEI; both are cached.
"""
from __future__ import annotations

import io
import math
import time
from datetime import date
from pathlib import Path

import httpx
import pandas as pd

from ..config import HazardSpec

STATIONS_URL = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt"
INVENTORY_URL = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-inventory.txt"
DAILY_URL = "https://www.ncei.noaa.gov/access/services/data/v1"


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def parse_stations(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines():
        if len(line) < 40:
            continue
        rows.append({"station": line[0:11].strip(), "lat": float(line[12:20]), "lon": float(line[21:30]),
                     "state": line[38:40].strip(), "station_name": line[41:71].strip()})
    return pd.DataFrame(rows)


def parse_inventory(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 6:
            rows.append({"station": parts[0], "element": parts[3], "first": int(parts[4]), "last": int(parts[5])})
    return pd.DataFrame(rows)


class NoaaClient:
    def __init__(self, cache_dir: str | Path = ".cache/noaa", transport: httpx.BaseTransport | None = None):
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.client = httpx.Client(timeout=120, transport=transport, follow_redirects=True)

    def _get(self, url: str, params: dict | None = None, name: str | None = None) -> str:
        key = name or (url.rsplit("/", 1)[-1] + "_" + "_".join(f"{k}-{v}" for k, v in sorted((params or {}).items())))
        path = self.cache / key.replace("/", "_").replace(",", "+")
        if path.exists():
            return path.read_text()
        last = None
        for attempt in range(6):
            try:
                r = self.client.get(url, params=params)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError("retryable", request=r.request, response=r)
                r.raise_for_status()
                path.write_text(r.text)
                return r.text
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:  # NCEI drops connections under load
                last = exc
                time.sleep(min(60, 3 * 2 ** attempt))
        raise RuntimeError(f"NOAA request failed after retries: {url} {params}") from last

    def stations(self) -> pd.DataFrame:
        return parse_stations(self._get(STATIONS_URL, name="ghcnd-stations.txt"))

    def inventory(self) -> pd.DataFrame:
        return parse_inventory(self._get(INVENTORY_URL, name="ghcnd-inventory.txt"))

    def daily(self, station: str, element: str, start: date, end: date) -> pd.DataFrame:
        params = {"dataset": "daily-summaries", "stations": station, "dataTypes": element,
                  "startDate": start.isoformat(), "endDate": end.isoformat(), "units": "metric", "format": "csv"}
        text = self._get(DAILY_URL, params)
        df = pd.read_csv(io.StringIO(text)) if text.strip() else pd.DataFrame()
        if df.empty or element not in df.columns:
            return pd.DataFrame(columns=["date", "value"])
        return pd.DataFrame({"date": pd.to_datetime(df["DATE"]).dt.date,
                             "value": pd.to_numeric(df[element], errors="coerce")}).dropna()


def nearest_stations(fac_lat, fac_lon, stations: pd.DataFrame, inventory: pd.DataFrame, spec: HazardSpec,
                     year: int) -> pd.DataFrame:
    ok = inventory[(inventory["element"] == spec.element) & (inventory["first"] <= year) &
                   (inventory["last"] >= year)]["station"]
    cand = stations[stations["station"].isin(set(ok))].copy()
    # cheap bounding box before haversine
    box = spec.station_radius_km / 111.0 + 0.5
    cand = cand[(cand["lat"].between(fac_lat - box, fac_lat + box)) &
                (cand["lon"].between(fac_lon - box * 1.5, fac_lon + box * 1.5))]
    if cand.empty:
        return cand
    cand["distance_km"] = [haversine_km(fac_lat, fac_lon, a, b) for a, b in zip(cand["lat"], cand["lon"])]
    cand = cand[cand["distance_km"] <= spec.station_radius_km]
    return cand.nsmallest(spec.max_stations, "distance_km")


def severity(series: pd.Series, spec: HazardSpec) -> dict:
    hit = series <= spec.threshold if spec.comparator == "<=" else series >= spec.threshold
    extreme = series.min() if spec.comparator == "<=" else series.max()
    return {"days_beyond": int(hit.sum()), "extreme": None if series.empty else float(extreme)}


def baseline_extreme(noaa: NoaaClient, station: str, spec: HazardSpec, start: date, end: date) -> float | None:
    """Median, over the prior `baseline_years`, of the extreme value in the same calendar window."""
    first = date(start.year - spec.baseline_years, start.month, start.day)
    last = date(end.year - 1, end.month, end.day)
    d = noaa.daily(station, spec.element, first, last)
    if d.empty:
        return None
    d["year"] = [x.year for x in d["date"]]
    md = [(x.month, x.day) for x in d["date"]]
    inside = [(start.month, start.day) <= m <= (end.month, end.day) for m in md]
    d = d[inside]
    per_year = d.groupby("year")["value"].min() if spec.comparator == "<=" else d.groupby("year")["value"].max()
    if len(per_year) < max(3, spec.baseline_years // 2):
        return None
    return float(per_year.median())


def facility_hazard(facilities: pd.DataFrame, spec: HazardSpec, start: date, end: date,
                    noaa: NoaaClient) -> pd.DataFrame:
    stations, inventory = noaa.stations(), noaa.inventory()
    rows = []
    for f in facilities.itertuples():
        near = nearest_stations(f.latitude, f.longitude, stations, inventory, spec, start.year)
        per_station = []
        for s in near.itertuples():
            d = noaa.daily(s.station, spec.element, start, end)
            if d.empty:
                continue
            rec = {"station": s.station, "distance_km": round(s.distance_km, 1), **severity(d["value"], spec)}
            if spec.baseline_years:
                rec["baseline_extreme"] = baseline_extreme(noaa, s.station, spec, start, end)
            per_station.append(rec)
        days = extreme = base = anomaly = None
        if per_station:
            # median across stations is robust to one bad station
            mid = len(per_station) // 2
            days = sorted(p["days_beyond"] for p in per_station)[mid]
            extreme = sorted(p["extreme"] for p in per_station)[mid]
            bases = sorted(p["baseline_extreme"] for p in per_station if p.get("baseline_extreme") is not None)
            if bases:
                base = bases[len(bases) // 2]
                anomaly = round(extreme - base, 1)
        exposed = None if days is None else days >= spec.min_days
        if exposed and spec.min_anomaly is not None:
            exposed = anomaly is not None and (anomaly <= spec.min_anomaly if spec.comparator == "<="
                                               else anomaly >= spec.min_anomaly)
        rows.append({"facility_id": f.facility_id, "stations_used": len(per_station),
                     "days_beyond": days, "extreme_value": extreme, "baseline_extreme": base,
                     "anomaly": anomaly, "hazard_exposed": exposed, "station_detail": per_station})
    return pd.DataFrame(rows)
