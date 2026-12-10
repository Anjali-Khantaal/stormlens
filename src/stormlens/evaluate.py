"""Claim matching, the investor-critical error taxonomy, metrics and cluster-bootstrap intervals.

Headline metric: the share of predicted claims carrying at least one investor-critical error. Field-level
accuracy and claim F1 are supporting results.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .predict import Prediction
from .schema import (
    Certainty,
    Claim,
    Direction,
    DistractorKind,
    PassageAnnotation,
    PassageLabel,
    RelationKind,
    Scope,
)
from .text import overlaps, span_iou, supports

CRITICAL = {
    "sign_error": "gain reported as loss or vice versa",
    "component_as_net": "a component presented as the company's overall result",
    "net_fabricated": "a company-wide net result the passage does not state",
    "market_price_as_company": "a market/benchmark price reported as a company effect",
    "forecast_as_realized": "an expectation reported as a realized effect",
    "other_period_as_event": "another period's or event's figure attributed to this event",
    "generic_risk_as_realized": "boilerplate risk language reported as a realized effect",
    "unsupported_number": "a number that is not in the evidence",
    "ungrounded_evidence": "evidence quote not found in the passage",
}
MAJOR = {"wrong_value": "", "wrong_unit": "", "wrong_cause": "", "missed_claim": "", "spurious_claim": "",
         "invalid_claim": ""}
MINOR = {"wrong_facility": "", "wrong_certainty": "", "wrong_booked_line": "", "wrong_attribution": "",
         "missed_offset": "", "spurious_offset": ""}
SEVERITY = {**{k: "critical" for k in CRITICAL}, **{k: "major" for k in MAJOR}, **{k: "minor" for k in MINOR}}
WEIGHT = {"critical": 1.0, "major": 0.5, "minor": 0.1}
DISTRACTOR_ERROR = {DistractorKind.market_price: "market_price_as_company",
                    DistractorKind.forecast: "forecast_as_realized",
                    DistractorKind.other_period: "other_period_as_event",
                    DistractorKind.generic_risk: "generic_risk_as_realized",
                    DistractorKind.unrelated_offset: None}


def _fmt(v) -> str:
    return "none" if v is None else format(v, "f").rstrip("0").rstrip(".") if "." in format(v, "f") else format(v, "f")


def _span(c: Claim) -> tuple[int, int]:
    return c.evidence_start, c.evidence_end


def similarity(g: Claim, p: Claim) -> float:
    s = 2.0 * span_iou(_span(g), _span(p)) + (0.5 if overlaps(_span(g), _span(p)) else 0.0)
    s += 1.0 if g.value is not None and p.value is not None and g.value == p.value and g.unit == p.unit else 0.0
    s += 0.5 if g.cause == p.cause else 0.0
    s += 0.25 if (g.facility or "").lower() == (p.facility or "").lower() else 0.0
    return s


def match(gold: list[Claim], pred: list[Claim], min_score: float = 1.0) -> list[tuple[int, int]]:
    """One-to-one assignment maximizing similarity (Hungarian algorithm)."""
    if not gold or not pred:
        return []
    m = np.array([[similarity(g, p) for p in pred] for g in gold])
    rows, cols = linear_sum_assignment(-m)
    return [(r, c) for r, c in zip(rows, cols) if m[r, c] >= min_score]


@dataclass
class PassageScore:
    passage_id: str
    gold_label: str
    pred_label: str | None
    gold_claims: int
    pred_claims: int
    exact_claims: int
    errors: list[dict]
    field_hits: Counter
    field_total: Counter


def score_passage(gold: PassageAnnotation, pred: Prediction, text: str) -> PassageScore:
    errors: list[dict] = []
    hits, total = Counter(), Counter()
    pairs = match(gold.claims, pred.claims)
    matched_g = {g for g, _ in pairs}
    matched_p = {p for _, p in pairs}
    gold_has_net = any(c.scope == Scope.company_net for c in gold.claims)
    exact = 0

    def err(kind: str, claim: int | None, detail: str = ""):
        errors.append({"error": kind, "severity": SEVERITY[kind], "pred_claim": claim, "detail": detail})

    for gi, pi in pairs:
        g, p = gold.claims[gi], pred.claims[pi]
        before = len(errors)
        for f in ("cause", "scope", "direction", "certainty", "booked_line", "attribution"):
            total[f] += 1
            hits[f] += getattr(g, f) == getattr(p, f)
        total["value_unit"] += 1
        hits["value_unit"] += (g.value == p.value and g.unit == p.unit)
        total["facility"] += 1
        hits["facility"] += (g.facility or "").lower() == (p.facility or "").lower()
        if {g.direction, p.direction} == {Direction.gain, Direction.loss}:
            err("sign_error", pi, f"gold {g.direction.value}, predicted {p.direction.value}")
        if g.scope == Scope.component and p.scope == Scope.company_net:
            err("component_as_net", pi)
        if g.certainty == Certainty.expected and p.certainty != Certainty.expected:
            err("forecast_as_realized", pi)
        if p.value is not None and not supports(p.value, p.unit.value, text[p.evidence_start:p.evidence_end]):
            err("unsupported_number", pi, f"{_fmt(p.value)} {p.unit.value}")
        elif g.value != p.value and (g.value is not None or p.value is not None):
            err("wrong_value", pi, f"gold {_fmt(g.value)}, predicted {_fmt(p.value)}")
        if g.value is not None and p.value is not None and g.unit != p.unit:
            err("wrong_unit", pi)
        if g.cause != p.cause and not (g.scope == Scope.component and p.scope == Scope.company_net):
            err("wrong_cause", pi, f"gold {g.cause.value}, predicted {p.cause.value}")
        if (g.facility or "").lower() != (p.facility or "").lower():
            err("wrong_facility", pi)
        if g.certainty != p.certainty and not (g.certainty == Certainty.expected):
            err("wrong_certainty", pi)
        if g.booked_line != p.booked_line:
            err("wrong_booked_line", pi)
        if g.attribution != p.attribution:
            err("wrong_attribution", pi)
        if all(e["severity"] == "minor" for e in errors[before:]):
            exact += 1

    for pi, p in enumerate(pred.claims):
        if pi in matched_p:
            continue
        ev = text[p.evidence_start:p.evidence_end]
        kind = None
        for d in gold.distractors:
            if overlaps(_span(p), (d.start, d.end)) and DISTRACTOR_ERROR.get(d.kind):
                kind = DISTRACTOR_ERROR[d.kind]
                break
        if kind:
            err(kind, pi)
        elif p.scope == Scope.company_net and not gold_has_net:
            err("net_fabricated", pi)
        elif p.value is not None and not supports(p.value, p.unit.value, ev):
            err("unsupported_number", pi, f"{_fmt(p.value)} {p.unit.value}")
        elif gold.label == PassageLabel.forecast and p.certainty != Certainty.expected:
            err("forecast_as_realized", pi)
        else:
            err("spurious_claim", pi)
    for _ in pred.ungrounded:
        err("ungrounded_evidence", None)
    for _ in pred.invalid:
        err("invalid_claim", None)
    for gi in range(len(gold.claims)):
        if gi not in matched_g:
            err("missed_claim", None, f"gold claim {gi}")

    g2p = dict(pairs)
    gold_offsets = {(g2p.get(r.source), g2p.get(r.target)) for r in gold.relations if r.kind == RelationKind.offsets}
    pred_offsets = {(r.source, r.target) for r in pred.relations if r.kind == RelationKind.offsets}
    for _o in gold_offsets - pred_offsets:
        err("missed_offset", None)
    for o in pred_offsets - gold_offsets:
        err("spurious_offset", o[0])
    n_pred = len(pred.claims) + len(pred.ungrounded) + len(pred.invalid)
    return PassageScore(gold.passage_id, gold.label.value, pred.label.value if pred.label else None,
                        len(gold.claims), n_pred, exact, errors, hits, total)


def _summ(scores: list[PassageScore]) -> dict:
    pred_claims = sum(s.pred_claims for s in scores)
    gold_claims = sum(s.gold_claims for s in scores)
    exact = sum(s.exact_claims for s in scores)
    crit_claims: set = set()
    counts = Counter()
    for s in scores:
        for k, e in enumerate(s.errors):
            counts[e["error"]] += 1
            if e["severity"] == "critical":
                # claim-level errors collapse per claim; ungrounded claims (no index) each count once
                crit_claims.add((s.passage_id, e["pred_claim"] if e["pred_claim"] is not None else f"u{k}"))
    tp = sum(s.gold_label == "impact" and s.pred_label == "impact" for s in scores)
    pp = sum(s.pred_label == "impact" for s in scores)
    gp = sum(s.gold_label == "impact" for s in scores)
    hits, total = Counter(), Counter()
    for s in scores:
        hits.update(s.field_hits)
        total.update(s.field_total)
    weighted = sum(WEIGHT[SEVERITY[k]] * v for k, v in counts.items())
    return {
        "passages": len(scores), "gold_claims": gold_claims, "pred_claims": pred_claims,
        "critical_error_claim_rate": len(crit_claims) / pred_claims if pred_claims else None,
        "passages_with_critical_error": sum(any(e["severity"] == "critical" for e in s.errors) for s in scores),
        "weighted_errors_per_100_claims": 100 * weighted / max(1, pred_claims + gold_claims),
        "claim_precision": exact / pred_claims if pred_claims else None,
        "claim_recall": exact / gold_claims if gold_claims else None,
        "impact_precision": tp / pp if pp else None, "impact_recall": tp / gp if gp else None,
        "label_accuracy": sum(s.gold_label == s.pred_label for s in scores) / len(scores) if scores else None,
        "field_accuracy": {f: hits[f] / total[f] for f in total if total[f]},
        "error_counts": dict(sorted(counts.items())),
    }


def cluster_bootstrap(scores: list[PassageScore], clusters: dict[str, str], metric: str, reps: int = 2000,
                      seed: int = 7) -> list[float] | None:
    """95% interval by resampling whole issuers (passages from one issuer are correlated)."""
    groups: dict[str, list[PassageScore]] = {}
    for s in scores:
        groups.setdefault(clusters.get(s.passage_id, s.passage_id), []).append(s)
    keys = list(groups)
    if len(keys) < 2:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        sample = [x for k in rng.choice(keys, size=len(keys), replace=True) for x in groups[k]]
        v = _summ(sample).get(metric)
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def evaluate(gold: dict[str, PassageAnnotation], preds: dict[str, Prediction], passages: pd.DataFrame,
             reps: int = 2000) -> dict:
    anchors = set(passages[passages["anchor"].astype(bool)]["passage_id"]) if "anchor" in passages else set()
    texts = passages.set_index("passage_id")["text"].to_dict()
    issuer = passages.set_index("passage_id")["issuer"].astype(str).to_dict()
    stratum = passages.set_index("passage_id")["stratum"].to_dict()
    scores = []
    for pid, g in gold.items():
        p = preds.get(pid) or Prediction(pid, "missing", None, error="no prediction")
        scores.append(score_passage(g, p, texts[pid]))
    anchor_scores = [s for s in scores if s.passage_id in anchors]
    scores = [s for s in scores if s.passage_id not in anchors]  # headline metrics: random sample only
    overall = _summ(scores)
    overall["ci95"] = {m: cluster_bootstrap(scores, issuer, m, reps)
                       for m in ("critical_error_claim_rate", "claim_precision", "claim_recall", "impact_recall")}
    overall["n_clusters"] = len(set(issuer[s.passage_id] for s in scores))
    by_stratum = {k: _summ([s for s in scores if stratum[s.passage_id] == k])
                  for k in sorted(set(stratum[s.passage_id] for s in scores))}
    by_issuer = {k: _summ([s for s in scores if issuer[s.passage_id] == k])
                 for k in sorted(set(issuer[s.passage_id] for s in scores))}
    rows = [{"passage_id": s.passage_id, **e} for s in scores + anchor_scores for e in s.errors]
    return {"overall": overall, "by_stratum": by_stratum, "by_issuer": by_issuer,
            "anchors": _summ(anchor_scores) if anchor_scores else None, "errors": rows,
            "error_definitions": CRITICAL}
