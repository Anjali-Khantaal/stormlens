"""Combine exposure layers into ranked watchlists and compare screens at equal review budgets.

The screen is a simple, transparent model of *modelled exposure*. Comparing it with *reported impact*
(from the gold dossier) is one of the project's research questions.
"""
from __future__ import annotations

import pandas as pd

SCREENS = ("snowfall_state", "hazard", "hazard_plus_gas")


def build_screens(facilities: pd.DataFrame, hazard: pd.DataFrame | None, gas: pd.DataFrame | None,
                  snowfall_states: list[str]) -> pd.DataFrame:
    df = facilities[["facility_id", "name", "state", "latitude", "longitude", "issuer_cik", "issuer"]].copy()
    hz_cols = [c for c in ("facility_id", "days_beyond", "extreme_value", "baseline_extreme", "anomaly",
                           "hazard_exposed") if hazard is not None and c in hazard]
    df = df.merge(hazard[hz_cols]
                  if hazard is not None else pd.DataFrame(columns=["facility_id"]), on="facility_id", how="left")
    df = df.merge(gas[["facility_id", "gas_exposed", "notices", "hub_spike_ratio"]]
                  if gas is not None else pd.DataFrame(columns=["facility_id"]), on="facility_id", how="left")
    for col, default in (("days_beyond", 0), ("hazard_exposed", False), ("gas_exposed", False),
                         ("notices", 0), ("hub_spike_ratio", None), ("extreme_value", None)):
        if col not in df:
            df[col] = default
    df["days_beyond"] = pd.to_numeric(df["days_beyond"]).fillna(0)
    df["hazard_exposed"] = df["hazard_exposed"].fillna(False).astype(bool)
    df["gas_exposed"] = df["gas_exposed"].fillna(False).astype(bool)
    df["score_snowfall_state"] = df["state"].isin(snowfall_states).astype(float)
    # severity = size of the departure from the station baseline when available, else days beyond threshold
    if "anomaly" in df and df["anomaly"].notna().any():
        severity = pd.to_numeric(df["anomaly"]).abs().fillna(df["days_beyond"])
    else:
        severity = df["days_beyond"]
    df["score_hazard"] = severity.where(df["hazard_exposed"], 0.0)
    # gas evidence ranks first, then hazard severity; ties are broken by facility id for determinism
    df["score_hazard_plus_gas"] = df["gas_exposed"].astype(float) * 100 + df["score_hazard"]
    return df


def watchlist(screened: pd.DataFrame, screen: str, budget: int) -> pd.DataFrame:
    col = f"score_{screen}"
    ranked = screened[screened[col] > 0].sort_values([col, "facility_id"], ascending=[False, True])
    return ranked.head(budget)


def evaluate_screens(screened: pd.DataFrame, affected_facilities: set[str], affected_issuers: set[int],
                     budgets: list[int]) -> pd.DataFrame:
    """Recall of facilities/issuers with reported impacts, and false alerts, at each review budget."""
    rows = []
    for screen in SCREENS:
        for b in budgets:
            w = watchlist(screened, screen, b)
            fac = set(w["facility_id"])
            iss = set(w["issuer_cik"].dropna().astype(int))
            rows.append({
                "screen": screen, "budget": b, "flagged": len(w),
                "facility_recall": len(fac & affected_facilities) / len(affected_facilities)
                if affected_facilities else None,
                "issuer_recall": len(iss & affected_issuers) / len(affected_issuers) if affected_issuers else None,
                "false_alert_facilities": len(fac - affected_facilities),
                "missed_facilities": sorted(affected_facilities - fac),
            })
    return pd.DataFrame(rows)
