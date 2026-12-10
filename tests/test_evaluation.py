"""Error taxonomy, matching, metrics, dossier and agreement on invented passages."""
from datetime import date
from decimal import Decimal

import pandas as pd

from stormlens.agreement import agreement, cohen_kappa
from stormlens.dossier import as_of, build_dossier, compare_dossiers, naive_total
from stormlens.evaluate import evaluate, match, score_passage
from stormlens.predict import Prediction, ground, rule_checks
from stormlens.schema import Claim, ModelOutput, PassageAnnotation
from stormlens.text import locate

TEXT = ("Facing shutdowns, we net settled gas contracts and recognized a gain of $95 million, which partly offset "
        "maintenance costs of $40 million caused by the outages. Henry Hub reached $23.50 per MMBtu.")


def span(q):
    s, e = locate(q, TEXT)
    return {"evidence_start": s, "evidence_end": e}


GOLD = PassageAnnotation(
    passage_id="p1", annotator="primary", label="impact",
    claims=[{"cause": "gas_contract", "scope": "component", "direction": "gain", "value": "95", "unit": "USDm",
             **span("recognized a gain of $95 million")},
            {"cause": "cost", "scope": "component", "direction": "loss", "value": "40", "unit": "USDm",
             **span("maintenance costs of $40 million caused by the outages")}],
    distractors=[{"kind": "market_price", **{"start": locate("Henry Hub reached $23.50 per MMBtu", TEXT)[0],
                                             "end": locate("Henry Hub reached $23.50 per MMBtu", TEXT)[1]}}],
    relations=[{"kind": "offsets", "source": 1, "target": 0}])


def out(claims, relations=None, label="impact"):
    base = {"booked_line": "not_stated", "certainty": "actual", "attribution": "dated_event", "facility": None,
            "metric": None, "period_type": "unknown"}
    return ModelOutput.model_validate({"label": label, "claims": [{**base, **c} for c in claims],
                                       "relations": relations or []})


def errors_of(pred):
    return {e["error"] for e in score_passage(GOLD, pred, TEXT).errors}


def test_perfect_prediction_has_no_errors():
    p = ground("p1", "m", TEXT, out([
        {"cause": "gas_contract", "scope": "component", "direction": "gain", "value": 95, "unit": "USDm",
         "evidence_quote": "recognized a gain of $95 million"},
        {"cause": "cost", "scope": "component", "direction": "loss", "value": 40, "unit": "USDm",
         "evidence_quote": "maintenance costs of $40 million caused by the outages"}],
        relations=[{"kind": "offsets", "source": 1, "target": 0}]))
    s = score_passage(GOLD, p, TEXT)
    assert s.errors == [] and s.exact_claims == 2


def test_copied_number_presented_as_net_is_critical():
    p = ground("p1", "m", TEXT, out([{"cause": "net_result", "scope": "company_net", "direction": "gain",
                                      "value": 95, "unit": "USDm",
                                      "evidence_quote": "recognized a gain of $95 million"}]))
    errs = errors_of(p)
    assert "component_as_net" in errs and "missed_claim" in errs and "missed_offset" in errs


def test_sign_error_price_as_cost_unsupported_and_ungrounded():
    p = ground("p1", "m", TEXT, out([
        {"cause": "gas_contract", "scope": "component", "direction": "loss", "value": 95, "unit": "USDm",
         "evidence_quote": "recognized a gain of $95 million"},
        {"cause": "cost", "scope": "component", "direction": "loss", "value": 23.5, "unit": "USD_per_MMBtu",
         "evidence_quote": "Henry Hub reached $23.50 per MMBtu"},
        {"cause": "cost", "scope": "component", "direction": "loss", "value": 41, "unit": "USDm",
         "evidence_quote": "maintenance costs of $40 million"},
        {"cause": "cost", "scope": "component", "direction": "loss", "value": 1, "unit": "USDm",
         "evidence_quote": "a quote that is not in the passage"}]))
    errs = errors_of(p)
    assert {"sign_error", "market_price_as_company", "unsupported_number", "ungrounded_evidence"} <= errs


def test_rule_checks_drop_unsupported_numbers_and_demote_net():
    p = ground("p1", "m", TEXT, out([
        {"cause": "net_result", "scope": "company_net", "direction": "gain", "value": 95, "unit": "USDm",
         "evidence_quote": "recognized a gain of $95 million"},
        {"cause": "cost", "scope": "component", "direction": "loss", "value": 41, "unit": "USDm",
         "evidence_quote": "maintenance costs of $40 million"}]))
    r = rule_checks(p, TEXT)
    assert len(r.claims) == 1 and r.claims[0].scope.value == "component"
    assert {f["check"] for f in r.flags} == {"net_without_net_language", "number_not_in_evidence"}


def test_matching_is_order_independent():
    a = GOLD.claims
    assert sorted(match(a, list(reversed(a)))) == [(0, 1), (1, 0)]


def test_evaluate_with_cluster_bootstrap():
    passages = pd.DataFrame([{"passage_id": "p1", "text": TEXT, "issuer": "A", "stratum": "likely_impact"},
                             {"passage_id": "p2", "text": "Nothing happened.", "issuer": "B",
                              "stratum": "background"}])
    gold = {"p1": GOLD, "p2": PassageAnnotation(passage_id="p2", annotator="primary", label="context")}
    preds = {"p1": ground("p1", "m", TEXT, out([{"cause": "gas_contract", "scope": "component",
                                                 "direction": "gain", "value": 95, "unit": "USDm",
                                                 "evidence_quote": "recognized a gain of $95 million"}])),
             "p2": Prediction("p2", "m", None)}
    rep = evaluate(gold, preds, passages, reps=200)
    o = rep["overall"]
    assert o["claim_precision"] == 1 and o["claim_recall"] == 0.5 and o["n_clusters"] == 2
    assert set(rep["by_stratum"]) == {"likely_impact", "background"}


def _claim(value, direction="gain", scope="component", cause="gas_contract"):
    return Claim(cause=cause, scope=scope, direction=direction, value=Decimal(value), unit="USDm",
                 evidence_start=0, evidence_end=5)


def test_dossier_deduplicates_restatements_and_tracks_dates():
    rows = pd.DataFrame([
        {"cik": 1, "filed": date(2021, 5, 5), "passage_id": "a", "accession": "x1", "doc_type": "EX-99.1",
         "claim": _claim("112")},
        {"cik": 1, "filed": date(2021, 5, 6), "passage_id": "b", "accession": "x2", "doc_type": "10-Q",
         "claim": _claim("112")},
        {"cik": 1, "filed": date(2021, 8, 6), "passage_id": "c", "accession": "x3", "doc_type": "10-Q",
         "claim": _claim("112")},
        {"cik": 1, "filed": date(2021, 5, 6), "passage_id": "d", "accession": "x2", "doc_type": "10-Q",
         "claim": _claim("40", direction="loss", cause="cost")}])
    fx = build_dossier(rows)
    assert len(fx) == 2
    gain = [e for e in fx if e.claim.direction.value == "gain"][0]
    assert gain.first_known == date(2021, 5, 5) and len(gain.restatements) == 2
    view = as_of(fx, 1, date(2021, 5, 5))
    assert len(view["effects"]) == 1 and view["net"] is None
    assert naive_total(rows, 1) == 112 * 3 - 40   # what double counting would report


def test_dossier_comparison_flags_double_counting():
    gold = build_dossier(pd.DataFrame([{"cik": 1, "filed": date(2021, 5, 5), "passage_id": "a", "accession": "x",
                                        "doc_type": "EX-99.1", "claim": _claim("112")}]))
    pred = build_dossier(pd.DataFrame([
        {"cik": 1, "filed": date(2021, 5, 5), "passage_id": "a", "accession": "x", "doc_type": "EX-99.1",
         "claim": _claim("112")},
        {"cik": 1, "filed": date(2021, 8, 6), "passage_id": "c", "accession": "y", "doc_type": "10-Q",
         "claim": _claim("112", cause="cost")}]))
    rep = compare_dossiers(gold, pred, [date(2021, 5, 5), date(2021, 8, 6)])
    assert rep["double_counted_effects"] == 1 and rep["first_known_lag_days"] == [0]


def test_agreement():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1
    g2 = GOLD.model_copy(update={"annotator": "recheck"})
    rep = agreement({"p1": GOLD}, {"p1": g2})
    assert rep["label_agreement"] == 1 and rep["claim_f1"] == 1 and rep["offset_agreement"] == 1
