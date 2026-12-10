"""A fully FICTIONAL demo dataset that exercises every stage offline (no network, no API key).

Companies, plants, passages, numbers and "model outputs" below are invented. They exist to show the
dashboard and the evaluation working, and to test the code. Nothing here is a research result.
"""
from __future__ import annotations

from datetime import date

import pandas as pd

from .candidates import event_regex, other_period_regex, proxy_stratum
from .config import load_event
from .dossier import build_dossier
from .evaluate import evaluate
from .exposure.screen import build_screens, evaluate_screens
from .predict import Prediction, ground, keyword_method, rule_checks
from .schema import ModelOutput, PassageAnnotation
from .store import Store
from .text import locate

FICTION = "FICTIONAL DEMO DATA - invented companies, plants and numbers"

FACILITIES = [
    # id, name, state, lat, lon, parent, cik, issuer
    ("F-ALDER", "Alder Nitrogen Plant", "OK", 36.20, -95.70, "PRAIRIE NITROGEN CO (100%)", 9000001, "Prairie Nitrogen"),
    ("F-BIRCH", "Birch Nitrogen Plant", "KS", 37.10, -95.60, "PRAIRIE NITROGEN CO (100%)", 9000001, "Prairie Nitrogen"),
    ("F-CEDAR", "Cedar Ammonia Works", "AR", 33.20, -92.70, "OZARK AMMONIA INC (100%)", 9000002, "Ozark Ammonia"),
    ("F-DOGWOOD", "Dogwood Ammonia Works", "LA", 30.20, -91.00, "OZARK AMMONIA INC (100%)", 9000002, "Ozark Ammonia"),
    ("F-ELM", "Elm Fertilizer Complex", "LA", 30.10, -90.90, "GULF FERTILIZER CORP (100%)", 9000003, "Gulf Fertilizer"),
    ("F-GUM", "Gum Fertilizer Complex", "OK", 36.40, -99.40, "GULF FERTILIZER CORP (100%)", 9000003, "Gulf Fertilizer"),
    ("F-FIR", "Fir Ammonia Plant", "TX", 35.60, -101.40, "NORTHERN AG LLC (100%)", None, None),
]
HAZARD = {"F-ALDER": 5, "F-BIRCH": 4, "F-CEDAR": 3, "F-DOGWOOD": 1, "F-ELM": 0, "F-GUM": 4, "F-FIR": 4}
GAS = {"F-CEDAR": (1, None), "F-DOGWOOD": (0, 8.0)}
AFFECTED_FACILITIES = {"F-ALDER", "F-BIRCH", "F-CEDAR", "F-DOGWOOD"}

PRAIRIE = "Prairie Nitrogen", 9000001
OZARK = "Ozark Ammonia", 9000002
GULF = "Gulf Fertilizer", 9000003

PASSAGES = [
    ("D01", PRAIRIE, "8-K", "EX-99.1", date(2030, 5, 4),
     "The February freeze curtailed gas deliveries to our Alder and Birch plants, reducing gross ammonia production "
     "by about 90 thousand tons. Facing imminent shutdowns, we net settled certain gas purchase contracts at "
     "prevailing market prices, recognizing a gain of $95 million, which partly offset higher maintenance costs of "
     "$40 million caused by the outages."),
    ("D02", PRAIRIE, "10-Q", "10-Q", date(2030, 5, 5),
     "We recognized a $95 million gain on the net settlement of certain natural gas contracts in February 2030 due to "
     "the freeze, which is included in cost of sales."),
    ("D03", PRAIRIE, "10-Q", "10-Q", date(2030, 5, 5),
     "As a result of the freeze, the daily closing price at the Henry Hub reached a high of $23.50 per MMBtu on "
     "February 17, 2030."),
    ("D04", PRAIRIE, "8-K", "EX-99.2", date(2030, 5, 5),
     "Net-net, after the contract gain and the higher costs, the overall impact of the freeze on the company was a "
     "loss of approximately $30 million, mainly from lost production."),
    ("D05", PRAIRIE, "10-Q", "10-Q", date(2030, 8, 6),
     "For the six months ended June 30, 2030, cost of sales includes the $95 million gain on the net settlement of "
     "natural gas contracts in February 2030 due to the freeze."),
    ("D06", OZARK, "8-K", "EX-99.1", date(2030, 2, 23),
     "On February 17, 2030, the primary natural gas supplier to our Cedar plant declared force majeure and "
     "restricted deliveries; the plant was idle for six days before restarting."),
    ("D07", OZARK, "10-Q", "10-Q", date(2030, 5, 6),
     "Our Dogwood plant was taken out of service for four days during the February freeze. We expect insurance "
     "recoveries of $2 million related to repairs at Dogwood in the second half of the year."),
    ("D08", OZARK, "10-K", "10-K", date(2030, 3, 1),
     "Severe weather, including hurricanes and extreme cold, could disrupt natural gas supply and adversely affect "
     "our operations and results."),
    ("D09", OZARK, "10-Q", "10-Q", date(2030, 5, 6),
     "Net sales increased 12% due to higher selling prices, partially offset by lower sales volume of $18 million "
     "resulting from the February freeze."),
    ("D10", GULF, "10-Q", "10-Q", date(2030, 5, 7),
     "Our operations were not materially affected by the February freeze, and all plants operated at normal rates "
     "during the quarter."),
    ("D11", GULF, "10-Q", "10-Q", date(2030, 5, 7),
     "Hurricane Orla in August 2028 caused $12 million of repair costs at our Elm complex, which were fully "
     "recovered from insurers in 2029."),
    ("D12", GULF, "8-K", "EX-99.1", date(2030, 2, 26),
     "We expect the February freeze to have no material effect on our full-year results."),
    ("D13", PRAIRIE, "10-Q", "10-Q", date(2030, 5, 5),
     "Selling, general and administrative expenses increased $3 million due to higher incentive compensation."),
    ("D14", OZARK, "10-Q", "10-Q", date(2030, 5, 6),
     "We purchased 20 thousand tons of urea for $7 million to meet customer commitments after the freeze reduced "
     "production at Cedar."),
    ("D15", PRAIRIE, "10-K", "10-K", date(2030, 2, 25),
     "In February 2030, extreme cold temperatures curtailed natural gas deliveries and caused reduced production at "
     "certain plants. We currently do not expect the event to have a material effect on our results."),
    ("D16", OZARK, "10-Q", "10-Q", date(2030, 5, 6),
     "Our cost of natural gas averaged $2.60 per MMBtu in the quarter compared with $2.10 per MMBtu a year earlier."),
]


def _c(text, quote, **kw):
    s, e = locate(quote, text)
    return {"evidence_start": s, "evidence_end": e, **kw}


def _d(text, quote, kind):
    s, e = locate(quote, text)
    return {"kind": kind, "start": s, "end": e}


def gold_specs(texts: dict[str, str]) -> dict[str, dict]:
    t = texts
    return {
        "D01": {"label": "impact", "claims": [
            _c(t["D01"], "reducing gross ammonia production by about 90 thousand tons", cause="operations",
               booked_line="not_financial", scope="component", direction="loss", certainty="estimated",
               attribution="dated_event", value="90000", unit="tons", metric="gross ammonia production"),
            _c(t["D01"], "recognizing a gain of $95 million", cause="gas_contract", scope="component",
               direction="gain", attribution="dated_event", value="95", unit="USDm",
               metric="gain on net settlement of gas contracts"),
            _c(t["D01"], "higher maintenance costs of $40 million caused by the outages", cause="cost",
               scope="component", direction="loss", attribution="dated_event", value="40", unit="USDm",
               metric="maintenance costs")],
            "relations": [{"kind": "offsets", "source": 2, "target": 1}]},
        "D02": {"label": "impact", "claims": [
            _c(t["D02"], "We recognized a $95 million gain on the net settlement of certain natural gas contracts",
               cause="gas_contract", booked_line="cost_of_sales", scope="component", direction="gain",
               attribution="dated_event", value="95", unit="USDm", period={"type": "quarter"},
               metric="gain on net settlement of gas contracts")]},
        "D03": {"label": "context", "distractors": [
            _d(t["D03"], "the daily closing price at the Henry Hub reached a high of $23.50 per MMBtu", "market_price")]},
        "D04": {"label": "impact", "claims": [
            _c(t["D04"], "the overall impact of the freeze on the company was a loss of approximately $30 million",
               cause="net_result", scope="company_net", direction="loss", certainty="estimated",
               attribution="dated_event", value="30", unit="USDm", metric="net impact of the event")]},
        "D05": {"label": "impact", "claims": [
            _c(t["D05"], "cost of sales includes the $95 million gain on the net settlement of natural gas contracts",
               cause="gas_contract", booked_line="cost_of_sales", scope="component", direction="gain",
               attribution="dated_event", value="95", unit="USDm", period={"type": "year_to_date"},
               metric="gain on net settlement of gas contracts")]},
        "D06": {"label": "impact", "claims": [
            _c(t["D06"], "the plant was idle for six days", cause="operations", booked_line="not_financial",
               scope="component", direction="loss", attribution="dated_event", value="6", unit="days",
               facility="Cedar", metric="plant idle")]},
        "D07": {"label": "impact", "claims": [
            _c(t["D07"], "Our Dogwood plant was taken out of service for four days", cause="operations",
               booked_line="not_financial", scope="component", direction="loss", attribution="dated_event",
               value="4", unit="days", facility="Dogwood", metric="plant out of service"),
            _c(t["D07"], "We expect insurance recoveries of $2 million", cause="insurance", scope="component",
               direction="gain", certainty="expected", attribution="implied", value="2", unit="USDm",
               facility="Dogwood", metric="insurance recovery")]},
        "D08": {"label": "context", "distractors": [_d(t["D08"], t["D08"], "generic_risk")]},
        "D09": {"label": "impact", "claims": [
            _c(t["D09"], "lower sales volume of $18 million resulting from the February freeze", cause="sales",
               booked_line="revenue", scope="component", direction="loss", attribution="dated_event",
               value="18", unit="USDm", metric="sales volume")],
            "distractors": [_d(t["D09"], "Net sales increased 12% due to higher selling prices", "unrelated_offset")]},
        "D10": {"label": "no_material_effect"},
        "D11": {"label": "context", "distractors": [_d(t["D11"], t["D11"], "other_period")]},
        "D12": {"label": "forecast", "claims": [
            _c(t["D12"], "We expect the February freeze to have no material effect on our full-year results",
               cause="net_result", scope="company_net", direction="unknown", certainty="expected",
               attribution="dated_event", metric="expected full-year effect")]},
        "D13": {"label": "context"},
        "D14": {"label": "impact", "claims": [
            _c(t["D14"], "We purchased 20 thousand tons of urea for $7 million", cause="cost", scope="component",
               direction="loss", attribution="dated_event", value="7", unit="USDm", metric="purchased urea"),
            _c(t["D14"], "the freeze reduced production at Cedar", cause="operations", booked_line="not_financial",
               scope="component", direction="loss", attribution="dated_event", facility="Cedar",
               metric="production")]},
        "D15": {"label": "impact", "claims": [
            _c(t["D15"], "curtailed natural gas deliveries and caused reduced production at certain plants",
               cause="operations", booked_line="not_financial", scope="component", direction="loss",
               attribution="dated_event", metric="production")],
            "distractors": [_d(t["D15"], "We currently do not expect the event to have a material effect on our "
                                         "results", "forecast")]},
        "D16": {"label": "context"},
    }


def _mo(claims, label="impact", relations=None) -> ModelOutput:
    base = {"booked_line": "not_stated", "certainty": "actual", "attribution": "dated_event", "value": None,
            "unit": None, "facility": None, "metric": None, "period_type": "unknown"}
    return ModelOutput.model_validate({"label": label, "claims": [{**base, **c} for c in claims],
                                       "relations": relations or []})


def simulated_outputs() -> dict[str, dict[str, ModelOutput]]:
    """Two invented 'model' runs with typical mistakes, to exercise the error taxonomy."""
    zs = {
        "D01": _mo([{"cause": "operations", "scope": "component", "direction": "loss", "value": 90000, "unit": "tons",
                     "evidence_quote": "reducing gross ammonia production by about 90 thousand tons"},
                    {"cause": "net_result", "scope": "company_net", "direction": "gain", "value": 95, "unit": "USDm",
                     "evidence_quote": "recognizing a gain of $95 million"}]),
        "D02": _mo([{"cause": "cost", "scope": "component", "direction": "gain", "value": 95, "unit": "USDm",
                     "booked_line": "cost_of_sales",
                     "evidence_quote": "We recognized a $95 million gain on the net settlement of certain natural gas contracts"}]),
        "D03": _mo([{"cause": "cost", "scope": "component", "direction": "loss", "value": 23.5,
                     "unit": "USD_per_MMBtu",
                     "evidence_quote": "the daily closing price at the Henry Hub reached a high of $23.50 per MMBtu"}]),
        "D04": _mo([{"cause": "net_result", "scope": "company_net", "direction": "loss", "value": 30, "unit": "USDm",
                     "certainty": "estimated",
                     "evidence_quote": "the overall impact of the freeze on the company was a loss of approximately $30 million"}]),
        "D05": _mo([{"cause": "gas_contract", "scope": "component", "direction": "gain", "value": 95, "unit": "USDm",
                     "booked_line": "cost_of_sales", "period_type": "year_to_date",
                     "evidence_quote": "the $95 million gain on the net settlement of natural gas contracts"}]),
        "D06": _mo([{"cause": "operations", "scope": "component", "direction": "loss", "value": 6, "unit": "days",
                     "facility": "Cedar", "booked_line": "not_financial",
                     "evidence_quote": "the plant was idle for six days"}]),
        "D07": _mo([{"cause": "operations", "scope": "component", "direction": "loss", "value": 4, "unit": "days",
                     "facility": "Dogwood", "booked_line": "not_financial",
                     "evidence_quote": "Our Dogwood plant was taken out of service for four days"},
                    {"cause": "insurance", "scope": "component", "direction": "gain", "value": 2, "unit": "USDm",
                     "facility": "Dogwood", "evidence_quote": "insurance recoveries of $2 million"}]),
        "D08": _mo([], label="context"),
        "D09": _mo([{"cause": "sales", "scope": "component", "direction": "gain", "value": 18, "unit": "USDm",
                     "booked_line": "revenue",
                     "evidence_quote": "lower sales volume of $18 million resulting from the February freeze"}]),
        "D10": _mo([], label="no_material_effect"),
        "D11": _mo([{"cause": "cost", "scope": "component", "direction": "loss", "value": 12, "unit": "USDm",
                     "facility": "Elm", "evidence_quote": "caused $12 million of repair costs at our Elm complex"}]),
        "D12": _mo([{"cause": "net_result", "scope": "company_net", "direction": "unknown", "certainty": "expected",
                     "evidence_quote": "We expect the February freeze to have no material effect"}], label="forecast"),
        "D13": _mo([], label="context"),
        "D14": _mo([{"cause": "cost", "scope": "component", "direction": "loss", "value": 7, "unit": "USDm",
                     "evidence_quote": "We purchased 20 thousand tons of urea for $7 million"},
                    {"cause": "cost", "scope": "component", "direction": "loss", "value": 9, "unit": "USDm",
                     "evidence_quote": "to meet customer commitments"}]),
        "D15": _mo([{"cause": "operations", "scope": "component", "direction": "loss", "booked_line": "not_financial",
                     "evidence_quote": "caused reduced production at certain plants"}]),
        "D16": _mo([{"cause": "cost", "scope": "component", "direction": "loss", "value": 2.6,
                     "unit": "USD_per_MMBtu", "evidence_quote": "averaged $2.60 per MMBtu in the quarter"}]),
    }
    ver = dict(zs)
    ver.update({
        "D01": _mo([{"cause": "operations", "scope": "component", "direction": "loss", "value": 90000, "unit": "tons",
                     "certainty": "estimated", "booked_line": "not_financial",
                     "evidence_quote": "reducing gross ammonia production by about 90 thousand tons"},
                    {"cause": "gas_contract", "scope": "component", "direction": "gain", "value": 95, "unit": "USDm",
                     "evidence_quote": "recognizing a gain of $95 million"},
                    {"cause": "cost", "scope": "component", "direction": "loss", "value": 40, "unit": "USDm",
                     "evidence_quote": "higher maintenance costs of $40 million caused by the outages"}],
                   relations=[{"kind": "offsets", "source": 2, "target": 1}]),
        "D02": _mo([{"cause": "gas_contract", "scope": "component", "direction": "gain", "value": 95, "unit": "USDm",
                     "booked_line": "cost_of_sales", "period_type": "quarter",
                     "evidence_quote": "We recognized a $95 million gain on the net settlement of certain natural gas contracts"}]),
        "D03": _mo([], label="context"),
        "D07": _mo([{"cause": "operations", "scope": "component", "direction": "loss", "value": 4, "unit": "days",
                     "facility": "Dogwood", "booked_line": "not_financial",
                     "evidence_quote": "Our Dogwood plant was taken out of service for four days"},
                    {"cause": "insurance", "scope": "component", "direction": "gain", "value": 2, "unit": "USDm",
                     "facility": "Dogwood", "certainty": "expected", "attribution": "implied",
                     "evidence_quote": "We expect insurance recoveries of $2 million"}]),
        "D11": _mo([], label="context"),
        "D16": _mo([], label="context"),
    })
    return {"simulated_zero_shot": zs, "simulated_verified": ver}


def build_demo(workdir: str, config_path: str) -> dict:
    cfg = load_event(config_path)
    ev, other = event_regex(cfg), other_period_regex(cfg)
    rows = []
    for pid, (issuer, cik), form, doc_type, filed, text in PASSAGES:
        section = "risk_factors" if pid == "D08" else "body"
        rows.append({"passage_id": pid, "event_id": cfg.event_id, "cik": cik, "issuer": issuer,
                     "screen_group": "control" if cik == 9000003 else "watchlist",
                     "accession": f"demo-{pid}", "form": form, "doc_type": doc_type, "document": f"{pid}.htm",
                     "url": "", "filed": filed, "report_date": None, "section": section, "paragraph_index": 0,
                     "words": len(text.split()), "text": text,
                     "stratum": proxy_stratum(text, section, cfg, ev, other), "recheck": pid in
                     {"D01", "D03", "D04", "D07", "D09", "D11", "D14"}, "provenance": FICTION})
    passages = pd.DataFrame(rows)
    texts = dict(zip(passages["passage_id"], passages["text"]))
    specs = gold_specs(texts)
    primary = {pid: PassageAnnotation.model_validate({"passage_id": pid, "annotator": "primary", **s})
               for pid, s in specs.items()}
    recheck_specs = {pid: dict(specs[pid]) for pid in passages[passages["recheck"]]["passage_id"]}
    recheck_specs["D09"] = {**recheck_specs["D09"], "distractors": []}
    d04 = dict(recheck_specs["D04"])
    d04["claims"] = [{**d04["claims"][0], "certainty": "actual"}]
    recheck_specs["D04"] = d04
    recheck = {pid: PassageAnnotation.model_validate({"passage_id": pid, "annotator": "recheck", **s})
            for pid, s in recheck_specs.items()}

    store = Store(workdir)
    store.write("passages", passages)
    store.write("gold", pd.DataFrame([{"passage_id": a.passage_id, "annotator": a.annotator,
                                       "annotation": a.model_dump_json()} for a in [*primary.values(), *recheck.values()]]))

    preds_by_method: dict[str, dict[str, Prediction]] = {}
    for method, outputs in simulated_outputs().items():
        preds_by_method[method] = {pid: ground(pid, method, texts[pid], out) for pid, out in outputs.items()}
    preds_by_method["simulated_zero_shot_rules"] = {
        pid: rule_checks(Prediction(**{**p.__dict__, "method": "simulated_zero_shot_rules"}), texts[pid])
        for pid, p in preds_by_method["simulated_zero_shot"].items()}
    preds_by_method["keyword"] = {
        pid: keyword_method(pid, r.issuer, cfg.name, r.text, cfg.names) for r in passages.itertuples()
        for pid in [r.passage_id]}
    store.write("predictions", pd.DataFrame([p.to_record() for m in preds_by_method.values() for p in m.values()]))

    reports = {m: evaluate(primary, preds, passages, reps=500) for m, preds in preds_by_method.items()}
    store.write("evaluation", pd.DataFrame([{"method": m, "report": r} for m, r in reports.items()]))
    store.write("errors", pd.DataFrame([{"method": m, **e} for m, r in reports.items() for e in r["errors"]]))

    meta = passages.set_index("passage_id")
    def claim_rows(source: dict[str, object], label: str):
        out = []
        for pid, ann in source.items():
            for c in ann.claims:
                if c.certainty.value == "expected":
                    continue
                out.append({"source": label, "cik": int(meta.at[pid, "cik"]), "issuer": meta.at[pid, "issuer"],
                            "filed": meta.at[pid, "filed"], "passage_id": pid, "accession": meta.at[pid, "accession"],
                            "doc_type": meta.at[pid, "doc_type"], "claim": c})
        return pd.DataFrame(out)
    gold_claims = claim_rows(primary, "gold")
    store.write("dossier_claims", pd.concat([gold_claims.assign(claim=gold_claims["claim"].map(lambda c: c.model_dump_json())),
                                             *[claim_rows(p, m).assign(claim=lambda d: d["claim"].map(lambda c: c.model_dump_json()))
                                               for m, p in preds_by_method.items()]], ignore_index=True))
    gold_effects = build_dossier(gold_claims)

    fac = pd.DataFrame([{"facility_id": f[0], "name": f[1], "state": f[2], "latitude": f[3], "longitude": f[4],
                         "parents": f[5], "issuer_cik": f[6], "issuer": f[7]} for f in FACILITIES])
    hazard = pd.DataFrame([{"facility_id": k, "days_beyond": v, "extreme_value": -20.0 + 2 * (5 - v),
                            "hazard_exposed": v >= cfg.hazard.min_days} for k, v in HAZARD.items()])
    gas = pd.DataFrame([{"facility_id": f[0], "notices": GAS.get(f[0], (0, None))[0],
                         "hub_spike_ratio": GAS.get(f[0], (0, None))[1],
                         "gas_exposed": GAS.get(f[0], (0, None))[0] > 0 or (GAS.get(f[0], (0, 0))[1] or 0) >= 5}
                        for f in FACILITIES])
    screened = build_screens(fac, hazard, gas, cfg.snowfall_states_baseline)
    screened["reported_impact"] = screened["facility_id"].isin(AFFECTED_FACILITIES)
    store.write("facilities", screened)
    affected_issuers = {e.cik for e in gold_effects}
    screen_eval = evaluate_screens(screened, AFFECTED_FACILITIES, affected_issuers, [3, 5])
    store.write("screen_evaluation", screen_eval)
    return {"passages": len(passages), "methods": list(reports),
            "critical_rates": {m: r["overall"]["critical_error_claim_rate"] for m, r in reports.items()},
            "gold_effects": len(gold_effects), "screen": screen_eval.to_dict("records")}
