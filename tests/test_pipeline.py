"""Data-pipeline tests with mocked HTTP and invented documents (no network)."""
import json
from datetime import date

import httpx
import pandas as pd

from stormlens.candidates import event_regex, other_period_regex, pool_from_documents, proxy_stratum
from stormlens.config import SamplingSpec, load_event
from stormlens.edgar import EdgarClient, FilingRef, parse_filing_index
from stormlens.entities import attach_issuers, norm_name, resolve
from stormlens.exposure.facilities import load_facilities, parse_parents
from stormlens.exposure.gas import gas_exposure
from stormlens.exposure.hazard import NoaaClient, facility_hazard
from stormlens.exposure.screen import build_screens, evaluate_screens
from stormlens.labelstudio import config_xml, import_annotations
from stormlens.llm import LLMClient
from stormlens.predict import verified, zero_shot
from stormlens.sampling import balanced_sample
from stormlens.schema import ModelOutput
from stormlens.sections import paragraphs

CFG = load_event("configs/events/uri_2021.yaml")


def test_configs_load_and_holdout_is_locked():
    beryl = load_event("configs/events/beryl_2024.yaml")
    assert beryl.role == "holdout" and beryl.holdout_locked
    assert load_event("configs/events/demo_fictional.yaml").role == "development"


HTML = """<html><body>
<ix:header><p>hidden xbrl</p></ix:header>
<div><p>Item 2. Management's Discussion and Analysis</p>
<p>Winter Storm Uri curtailed gas deliveries in February 2021 and we idled two plants for five days.</p>
<p>Winter Storm Uri curtailed gas deliveries in February 2021 and we idled two plants for five days.</p>
<table><tr><td>Net sales</td><td>$</td><td>1,048</td></tr><tr><td>Cost of sales</td><td>759</td></tr></table>
</div><p>Item 1A. Risk Factors</p>
<p>Severe weather, including winter storms and hurricanes, could disrupt our operations and results.</p>
</body></html>"""


def test_sections_and_pool():
    ps = paragraphs(HTML)
    assert all("hidden xbrl" not in p.text for p in ps)
    assert any(p.is_table and "1,048" in p.text for p in ps)
    assert ps[-1].section == "risk_factors"
    pool = pool_from_documents(CFG, [{"cik": 1, "issuer": "A", "accession": "0001-21-1", "form": "10-Q",
                                      "doc_type": "10-Q", "document": "a.htm", "filed": date(2021, 5, 6),
                                      "html": HTML}])
    assert len(pool) == 2  # duplicate paragraph removed, table rows excluded
    assert set(pool["stratum"]) == {"likely_impact", "hn_generic_risk"}


def test_proxy_strata():
    ev, other = event_regex(CFG), other_period_regex(CFG)
    f = lambda t, s="body": proxy_stratum(t, s, CFG, ev, other)  # noqa: E731
    assert f("The daily closing price at the Henry Hub reached $23.61 per MMBtu.") == "hn_market_price"
    assert f("Winter Storm Uri curtailed natural gas deliveries to two of our plants.") == "likely_impact"
    assert f("Extreme cold forced a shutdown of production at our Pryor facility.") == "likely_impact"
    assert f("Security during curing was improved.") == "background"   # 'Uri' must not match inside words
    # wording the old rules missed: any paragraph naming the event is a candidate
    assert f("Winter Storm Uri negatively impacted shipments from both our fertilizer facilities.") == "likely_impact"
    assert f("Our Cherokee Facility was not materially impacted by the extreme cold weather.") == "likely_impact"
    assert f("As a result of Winter Storm Uri, the daily closing price at the Henry Hub reached $23.61 per MMBtu.") \
        == "hn_market_price"
    assert f("Extreme cold could disrupt our operations.", "risk_factors") == "hn_generic_risk"
    assert f("Hurricane Laura in 2020 damaged our dock and we recorded repairs.") == "hn_other_period"
    assert f("Hurricane Laura in 2020 delayed shipments to customers.") == "hn_other_period"
    assert f("Sales rose on higher prices, partially offset by lower volumes.") == "hn_unrelated_offset"
    assert f("We appointed a new chief financial officer.") == "background"


def test_balanced_sample_respects_mix_and_caps():
    rows = []
    for i in range(400):
        stratum = ["likely_impact", "hn_market_price", "hn_generic_risk", "hn_other_period",
                   "hn_unrelated_offset", "background"][i % 6]
        rows.append({"passage_id": f"p{i}", "cik": i % 5, "issuer": f"I{i % 5}", "doc_type": ["10-Q", "EX-99.1"][i % 2],
                     "filed": date(2021, 5, 1), "paragraph_index": i, "stratum": stratum, "text": f"t{i}"})
    spec = SamplingSpec(size=60, max_issuer_share=0.3)
    s1, rep = balanced_sample(pd.DataFrame(rows), spec)
    s2, _ = balanced_sample(pd.DataFrame(rows), spec)
    assert list(s1["passage_id"]) == list(s2["passage_id"])  # deterministic
    assert len(s1) == 60 and rep["achieved"]["likely_impact"] == 30 and not rep["shortfall"]
    assert s1.groupby("cik").size().max() <= 18
    assert 0 < s1["recheck"].sum() < 60


def test_anchors_are_added_and_flagged():
    rows = [{"passage_id": f"p{i}", "cik": i % 3, "issuer": "x", "doc_type": "10-Q", "filed": date(2021, 5, 1),
             "paragraph_index": i, "stratum": "background", "text": f"text {i}"} for i in range(30)]
    rows.append({"passage_id": "hh", "cik": 1, "issuer": "x", "doc_type": "10-Q", "filed": date(2021, 5, 1),
                 "paragraph_index": 99, "stratum": "hn_market_price", "text": "Henry Hub reached $23.61 per MMBtu."})
    spec = SamplingSpec(size=10, max_issuer_share=1.0, target_mix={"background": 1.0},
                        anchors=["Henry Hub reached $23.61", "not in pool"])
    s, rep = balanced_sample(pd.DataFrame(rows), spec)
    assert s.set_index("passage_id").loc["hh", "anchor"] and s["anchor"].sum() == 1
    assert rep["anchors_not_found"] == ["not in pool"] and len(s) == 11


def test_sample_reports_shortfall_instead_of_padding():
    rows = [{"passage_id": f"p{i}", "cik": i, "issuer": "x", "doc_type": "10-Q", "filed": date(2021, 5, 1),
             "paragraph_index": i, "stratum": "background" if i else "likely_impact", "text": f"t{i}"} for i in range(50)]
    s, rep = balanced_sample(pd.DataFrame(rows), SamplingSpec(size=20, max_issuer_share=1.0))
    assert rep["shortfall"]["likely_impact"] == 9 and len(s) < 20


INDEX_HTML = """<table class="tableFile" summary="Document Format Files">
<tr><th>Seq</th><th>Description</th><th>Document</th><th>Type</th><th>Size</th></tr>
<tr><td>1</td><td>8-K</td><td><a href="/ix?doc=/Archives/edgar/data/1/000000000121000011/a8k.htm">a8k.htm</a></td><td>8-K</td><td>1</td></tr>
<tr><td>2</td><td>PRESS RELEASE</td><td><a href="/Archives/edgar/data/1/000000000121000011/ex991.htm">ex991.htm</a></td><td>EX-99.1</td><td>1</td></tr>
<tr><td>3</td><td>GRAPHIC</td><td><a href="/Archives/edgar/data/1/000000000121000011/logo.jpg">logo.jpg</a></td><td>GRAPHIC</td><td>1</td></tr>
</table>"""


def test_edgar_client_with_mock(tmp_path):
    subs = {"filings": {"recent": {"form": ["8-K", "4"], "filingDate": ["2021-05-05", "2021-05-06"],
                                   "accessionNumber": ["0000000001-21-000011", "x"], "reportDate": ["2021-05-05", ""],
                                   "primaryDocument": ["a8k.htm", "y"]}, "files": []}}
    calls = []

    def handler(request: httpx.Request):
        calls.append(str(request.url))
        assert "@" in request.headers["User-Agent"]
        if "submissions" in str(request.url):
            return httpx.Response(200, json=subs)
        return httpx.Response(200, text=INDEX_HTML)

    c = EdgarClient("Test User test@example.org", tmp_path, 1000, httpx.MockTransport(handler))
    fs = c.filings(1, ["8-K"], date(2021, 2, 1), date(2021, 11, 1))
    assert len(fs) == 1 and fs[0].form == "8-K"
    docs = c.documents(fs[0])
    assert [d.doc_type for d in docs] == ["8-K", "EX-99.1"]
    assert docs[0].url.startswith("https://www.sec.gov/Archives/")
    c.filings(1, ["8-K"], date(2021, 2, 1), date(2021, 11, 1))
    assert sum("submissions" in u for u in calls) == 1  # cached


def test_entities_and_facilities(tmp_path):
    assert norm_name("CF Industries Holdings, Inc.") == norm_name("CF INDUSTRIES HOLDINGS INC") == "cf industries"
    assert parse_parents("A CORP (60%); B LLC (40%)") == [{"name": "A CORP", "share": 60.0},
                                                          {"name": "B LLC", "share": 40.0}]
    csv = tmp_path / "f.csv"
    csv.write_text("GHGRP ID,FACILITY NAME,LATITUDE,LONGITUDE,STATE,PARENT COMPANIES,PRIMARY NAICS CODE,SUBPARTS\n"
                   "1,Plant One,36.2,-95.7,OK,ACME NITROGEN INC (100%),325311,\"C,G\"\n"
                   "2,Plant Two,30.1,-90.9,LA,ACME NITROGEN INC (50%); OTHER CO (50%),325311,G\n"
                   "3,Refinery,29.7,-95.2,TX,BIG OIL CORP (100%),324110,Y\n")
    fac = load_facilities(csv, CFG.facilities)
    assert list(fac["facility_id"]) == ["1", "2"]
    res = resolve(["ACME NITROGEN INC", "OTHER CO"], [{"cik": 9, "ticker": "ACM", "title": "Acme Nitrogen, Inc."}])
    assert res.set_index("parent").loc["ACME NITROGEN INC", "cik"] == 9
    fac = attach_issuers(fac, res)
    assert fac["issuer_cik"].tolist() == [9, 9]


def test_hazard_gas_and_screens(tmp_path):
    stations = "USW00000001  36.1000  -95.8000  200.0 OK TULSA TEST\nUSW00000002  45.0000 -100.0000  300.0 SD FAR AWAY\n"
    inventory = "USW00000001  36.1000  -95.8000 TMIN 1950 2024\nUSW00000002  45.0000 -100.0000 TMIN 1950 2024\n"
    daily = "STATION,DATE,TMIN\nUSW00000001,2021-02-14,-15.0\nUSW00000001,2021-02-15,-20.5\nUSW00000001,2021-02-16,-8.0\n"

    def handler(request):
        u = str(request.url)
        return httpx.Response(200, text=stations if "ghcnd-stations" in u else inventory if "ghcnd-inventory" in u else daily)

    noaa = NoaaClient(tmp_path, httpx.MockTransport(handler))
    fac = pd.DataFrame([{"facility_id": "1", "name": "P1", "state": "AR", "latitude": 36.2, "longitude": -95.7,
                         "issuer_cik": 9, "issuer": "Acme"},
                        {"facility_id": "2", "name": "P2", "state": "OK", "latitude": 30.0, "longitude": -80.0,
                         "issuer_cik": 8, "issuer": "Beta"}])
    hz = facility_hazard(fac, CFG.hazard, CFG.window_start, CFG.window_end, noaa)
    assert hz.set_index("facility_id").loc["1", "days_beyond"] == 2
    assert hz.set_index("facility_id").loc["2", "stations_used"] == 0

    links = tmp_path / "links.csv"
    links.write_text("facility_id,pipeline,hub,link_source_url,link_as_of\n1,PipeA,HubA,u,2020-06-30\n")
    notices = tmp_path / "notices.csv"
    notices.write_text("pipeline,notice_type,start,end,source_url\nPipeA,force_majeure,2021-02-15,2021-02-19,u\n")
    gas = gas_exposure(["1", "2"], links, notices, None, CFG.window_start, CFG.window_end)
    assert gas.set_index("facility_id").loc["1", "gas_exposed"] and not gas.set_index("facility_id").loc["2", "gas_exposed"]

    late = tmp_path / "late.csv"
    late.write_text("facility_id,pipeline,hub,link_source_url,link_as_of\n1,PipeA,HubA,u,2021-03-01\n")
    try:
        gas_exposure(["1"], late, None, None, CFG.window_start, CFG.window_end)
        raise AssertionError("leakage not caught")
    except ValueError:
        pass

    screened = build_screens(fac, hz, gas, CFG.snowfall_states_baseline)
    ev = evaluate_screens(screened, {"1"}, {9}, [1])
    by = ev.set_index("screen")["facility_recall"]
    assert by["snowfall_state"] == 0 and by["hazard_plus_gas"] == 1  # the Arkansas-style miss


def test_labelstudio_roundtrip(tmp_path):
    assert "perRegion" in config_xml() and 'value="offsets"' in config_xml()
    text = "We recognized a $95 million gain, which partly offset repair costs of $40 million."
    export = [{"data": {"passage_id": "p1", "text": text}, "annotations": [{"completed_by": {"email": "me@x"},
              "result": [
                  {"id": "r1", "from_name": "span", "to_name": "text", "type": "labels",
                   "value": {"start": 3, "end": 32, "labels": ["Claim"]}},
                  {"id": "r1", "from_name": "cause", "type": "choices", "value": {"choices": ["gas_contract"]}},
                  {"id": "r1", "from_name": "scope", "type": "choices", "value": {"choices": ["component"]}},
                  {"id": "r1", "from_name": "direction", "type": "choices", "value": {"choices": ["gain"]}},
                  {"id": "r1", "from_name": "unit", "type": "choices", "value": {"choices": ["USDm"]}},
                  {"id": "r1", "from_name": "value", "type": "textarea", "value": {"text": ["95"]}},
                  {"id": "r2", "from_name": "span", "type": "labels",
                   "value": {"start": 54, "end": 81, "labels": ["Claim"]}},
                  {"id": "r2", "from_name": "cause", "type": "choices", "value": {"choices": ["cost"]}},
                  {"id": "r2", "from_name": "scope", "type": "choices", "value": {"choices": ["component"]}},
                  {"id": "r2", "from_name": "direction", "type": "choices", "value": {"choices": ["loss"]}},
                  {"id": "r2", "from_name": "unit", "type": "choices", "value": {"choices": ["USDm"]}},
                  {"id": "r2", "from_name": "value", "type": "textarea", "value": {"text": ["40"]}},
                  {"from_id": "r2", "to_id": "r1", "type": "relation", "labels": ["offsets"]},
                  {"id": "pl", "from_name": "passage_label", "type": "choices", "value": {"choices": ["impact"]}},
              ]}]}]
    path = tmp_path / "export.json"
    path.write_text(json.dumps(export))
    [ann] = import_annotations(path, {"me@x": "primary"})
    assert ann.annotator == "primary" and len(ann.claims) == 2 and ann.offset_mentioned
    assert text[ann.claims[0].evidence_start:ann.claims[0].evidence_end] == "recognized a $95 million gain"


def _mock_llm(responses):
    def handler(request):
        body = json.loads(request.content)
        assert body["response_format"]["json_schema"]["strict"] is True
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(responses.pop(0))}}],
                                         "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
    return httpx.MockTransport(handler)


def test_zero_shot_and_verifier_with_mocked_llm(tmp_path):
    text = "As a result of the storm, the Henry Hub price reached $23.61 per MMBtu, and we recorded a $6.8 million gain."
    first = {"label": "impact", "relations": [], "claims": [
        {"cause": "cost", "booked_line": "not_stated", "scope": "component", "direction": "loss",
         "certainty": "actual", "attribution": "dated_event", "value": 23.61, "unit": "USD_per_MMBtu",
         "facility": None, "metric": None, "period_type": "event",
         "evidence_quote": "the Henry Hub price reached $23.61 per MMBtu"},
        {"cause": "net_result", "booked_line": "not_stated", "scope": "company_net", "direction": "gain",
         "certainty": "actual", "attribution": "dated_event", "value": 6.8, "unit": "USDm",
         "facility": None, "metric": None, "period_type": "event", "evidence_quote": "a $6.8 million gain"}]}
    critic = {"label": "impact", "relations": [], "verdicts": [
        {"index": 0, "verdict": "drop", "reason": "market price", "revised": None},
        {"index": 1, "verdict": "revise", "reason": "component", "revised": {**first["claims"][1],
                                                                             "cause": "gas_contract",
                                                                             "scope": "component"}}]}
    client = LLMClient("openai", "fixture", "http://local/v1", cache_dir=tmp_path,
                       transport=_mock_llm([first, critic]))
    base = zero_shot(client, "p", "Acme", "storm", text)
    assert len(base.claims) == 2 and base.input_tokens == 10
    v = verified(client, base, "Acme", "storm", text)
    assert [(c.cause.value, c.scope.value) for c in v.claims] == [("gas_contract", "component")]
    assert any(f["check"] == "net_without_net_language" for f in v.flags)
    ModelOutput.model_validate(first | {"claims": [first["claims"][0]]})


def test_anthropic_tool_use_shape(tmp_path):
    def handler(request):
        body = json.loads(request.content)
        assert body["tool_choice"]["type"] == "tool" and request.headers["anthropic-version"]
        return httpx.Response(200, json={"content": [{"type": "tool_use", "name": "ModelOutput",
                                                       "input": {"label": "context", "claims": [], "relations": []}}],
                                         "usage": {"input_tokens": 3, "output_tokens": 2}})
    client = LLMClient("anthropic", "fixture", "http://local/v1", "k", tmp_path, transport=httpx.MockTransport(handler))
    p = zero_shot(client, "p", "Acme", "storm", "Nothing to report.")
    assert p.label.value == "context" and p.error is None
    p2 = zero_shot(client, "p", "Acme", "storm", "Nothing to report.")  # served from cache
    assert p2.label.value == "context"


def test_filing_index_parser():
    f = FilingRef(1, "0000000001-21-000011", "8-K", date(2021, 5, 5), None, "a8k.htm")
    assert len(parse_filing_index(INDEX_HTML, f)) == 2
