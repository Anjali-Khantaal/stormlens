"""Level 2: a running, de-duplicated record of an event's effects on one company, as of each date.

A figure repeated in a later filing (e.g. a first-quarter gain restated in the six-month report) is the
same effect, first known on the date of its earliest disclosure. Components are never summed into a
net figure; the net position is only what the issuer explicitly stated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from .schema import Claim, Scope


@dataclass
class Effect:
    effect_id: str
    cik: int
    key: tuple
    claim: Claim
    first_known: date
    first_source: str
    restatements: list[dict] = field(default_factory=list)


def _same_effect(a: Claim, b: Claim) -> bool:
    if a.key()[:3] != b.key()[:3]:
        return False
    if (a.facility or "").lower() != (b.facility or "").lower():
        return False
    if a.value is not None and b.value is not None:
        return a.unit == b.unit and a.value == b.value
    # qualitative effects: same cause/scope/direction/facility, and same metric when both name one
    if a.value is None and b.value is None:
        return not (a.metric and b.metric) or a.metric.strip().lower() == b.metric.strip().lower()
    return False


def build_dossier(claims: pd.DataFrame) -> list[Effect]:
    """claims: rows with cik, filed (date), passage_id, accession, doc_type, claim (Claim)."""
    effects: list[Effect] = []
    for row in claims.sort_values(["cik", "filed", "accession", "passage_id"]).itertuples():
        src = {"passage_id": row.passage_id, "accession": row.accession, "doc_type": row.doc_type,
               "filed": row.filed}
        for e in effects:
            if e.cik == row.cik and _same_effect(e.claim, row.claim):
                e.restatements.append(src)
                break
        else:
            effects.append(Effect(f"{row.cik}-{len(effects)}", int(row.cik), row.claim.key(), row.claim,
                                  row.filed, row.passage_id))
    return effects


def as_of(effects: list[Effect], cik: int, when: date) -> dict:
    known = [e for e in effects if e.cik == cik and e.first_known <= when]
    nets = [e for e in known if e.claim.scope == Scope.company_net]
    comps = [e for e in known if e.claim.scope == Scope.component]
    return {"as_of": when, "effects": known, "net": nets[-1] if nets else None, "components": comps,
            "net_status": "explicitly disclosed" if nets else "not disclosed (components only; do not sum)"}


def naive_total(claims: pd.DataFrame, cik: int, unit: str = "USDm") -> float:
    """What double counting would produce: summing every signed USD figure in every filing."""
    total = 0.0
    for row in claims[claims["cik"] == cik].itertuples():
        c = row.claim
        if c.unit is not None and c.unit.value == unit and c.value is not None:
            total += float(c.value) * (1 if c.direction.value == "gain" else -1 if c.direction.value == "loss" else 0)
    return total


def compare_dossiers(gold: list[Effect], pred: list[Effect], dates: list[date]) -> dict:
    """Effect recall/precision as of each disclosure date, double counts and timeliness."""
    def find(e, pool):
        return [p for p in pool if p.cik == e.cik and _same_effect(p.claim, e.claim)]

    def same_money(e, pool):
        # the same amount counted again under a different label (e.g. a restated gain filed as a new effect)
        return [p for p in pool if p.cik == e.cik and e.claim.value is not None and p.claim.value == e.claim.value
                and p.claim.unit == e.claim.unit]

    double = sum(max(0, len(same_money(g, pred)) - 1) for g in gold if g.claim.value is not None)
    timeliness = []
    for g in gold:
        m = find(g, pred)
        if m:
            timeliness.append((min(x.first_known for x in m) - g.first_known).days)
    by_date = []
    for d in dates:
        gk = [g for g in gold if g.first_known <= d]
        pk = [p for p in pred if p.first_known <= d]
        rec = sum(bool(find(g, pk)) for g in gk) / len(gk) if gk else None
        prec = sum(bool(find(p, gk)) for p in pk) / len(pk) if pk else None
        by_date.append({"as_of": d.isoformat(), "gold_effects": len(gk), "pred_effects": len(pk),
                        "effect_recall": rec, "effect_precision": prec})
    return {"double_counted_effects": double, "first_known_lag_days": timeliness, "by_date": by_date}
