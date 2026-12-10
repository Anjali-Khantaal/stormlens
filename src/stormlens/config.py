"""Event configuration (one YAML file per event in configs/events)."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class HazardSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    element: Literal["TMIN", "TMAX", "WSF2", "WSF5", "PRCP"]
    comparator: Literal["<=", ">="]
    threshold: float = Field(description="Metric units: deg C for temperatures, m/s for wind, mm for rain")
    min_days: int = 1
    baseline_years: int = Field(0, description="If > 0, compare with the same calendar window in prior years")
    min_anomaly: float | None = Field(None, description="Required departure from the baseline window extreme "
                                         "(negative for cold, positive for wind/rain)")
    station_radius_km: float = 60.0
    max_stations: int = 3


class FacilityFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    naics_prefixes: list[str] = Field(default_factory=list)
    subparts: list[str] = Field(default_factory=list)
    states: list[str] = Field(default_factory=list)


class SamplingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    size: int = 160
    seed: str = "stormlens-v3"
    target_mix: dict[str, float] = Field(default_factory=lambda: {
        "likely_impact": 0.50, "hn_market_price": 0.10, "hn_generic_risk": 0.08, "hn_other_period": 0.08,
        "hn_unrelated_offset": 0.09, "background": 0.15})
    max_issuer_share: float = 0.30
    min_words: int = 12
    max_words: int = 250
    recheck_share: float = Field(0.2, description="Share of the sample labelled a second time, later and in a "
                                 "different order, to measure label consistency (test-retest agreement)")
    anchors: list[str] = Field(default_factory=list, description="Text fragments of known challenge passages "
                               "added on top of the random sample; flagged and reported separately")


class EventConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_id: str
    name: str
    hazard_type: str
    names: list[str] = Field(description="Names and descriptions used in filings, for proxy strata only")
    window_start: date
    window_end: date
    disclosure_start: date
    disclosure_end: date
    role: Literal["development", "holdout"]
    holdout_locked: bool = False
    hazard: HazardSpec
    facilities: FacilityFilter = Field(default_factory=FacilityFilter)
    snowfall_states_baseline: list[str] = Field(default_factory=list)
    forms: list[str] = Field(default_factory=lambda: ["8-K", "10-Q", "10-K", "6-K", "40-F"])
    control_issuers: int = 3
    sampling: SamplingSpec = Field(default_factory=SamplingSpec)
    notes: str | None = None


def load_event(path: str | Path) -> EventConfig:
    return EventConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
