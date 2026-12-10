"""Command-line interface. Run `stormlens <command> --help` for options.

Typical order for a real event:
  codebook -> facilities -> hazard -> gas -> screen -> collect -> sample -> (label in Label Studio)
  -> import-labels -> agreement -> freeze -> run (each method) -> evaluate -> dossier -> screen-eval -> dashboard
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import codebook
from .config import EventConfig, load_event
from .store import Store

ROOT = Path.cwd()


DATASET_FILES = {"sample": "sample.csv", "pool": "pool.parquet", "facilities": "facilities.csv",
                 "hazard": "hazard.csv", "entity_resolution": "entity_resolution.csv", "issuers": "issuers.csv",
                 "screen_evaluation": "screen_evaluation.csv"}


def _store(cfg: EventConfig, work: str) -> Store:
    """Open the event's local store. On a fresh copy of the repository (no store yet), load the published
    dataset from data/<event_id>/ so labelling and evaluation work without re-downloading any filings."""
    s = Store(Path(work) / cfg.event_id)
    src = Path("data") / cfg.event_id
    if not s.has("sample") and (src / "sample.csv").exists():
        for table, name in DATASET_FILES.items():
            path = src / name
            if path.exists():
                df = pd.read_parquet(path) if name.endswith(".parquet") else pd.read_csv(path)
                s.write(table, df)
        for name in ("sample_report.json",):
            if (src / name).exists():
                (s.dir / name).write_text((src / name).read_text(encoding="utf-8"), encoding="utf-8")
        print(f"(loaded the published dataset from {src} into {s.dir})")
    return s


def _json_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        if c in df:
            df[c] = df[c].map(lambda v: json.loads(v) if isinstance(v, str) and v[:1] in "[{" else v)
    return df


def cmd_codebook(a):
    Path("docs").mkdir(exist_ok=True)
    Path("labelstudio").mkdir(exist_ok=True)
    from .labelstudio import config_xml
    Path("docs/CODEBOOK.md").write_text(codebook.render_markdown(), encoding="utf-8")
    Path("labelstudio/config.xml").write_text(config_xml(), encoding="utf-8")
    print(f"docs/CODEBOOK.md and labelstudio/config.xml written (rules hash {codebook.rules_hash()[:12]})")


def cmd_demo(a):
    from .demo import build_demo
    out = build_demo(str(Path(a.work) / "demo_fictional"), a.config)
    print(json.dumps(out, indent=1, default=str))
    print("FICTIONAL demo built. Open it with: stormlens dashboard --event", a.config)


def cmd_epa_facilities(a):
    from .exposure.facilities import build_from_epa_datasets
    out = build_from_epa_datasets(a.summary, a.parents, a.year, a.out)
    print(f"{len(out)} facilities written to {a.out}")


def cmd_export(a):
    """Write the event's dataset as plain files (CSV/Parquet/JSON) for sharing and archiving."""
    cfg = load_event(a.event)
    s = _store(cfg, a.work)
    out = Path(a.out or f"data/{cfg.event_id}")
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for table, fmt in (("facilities", "csv"), ("hazard", "csv"), ("entity_resolution", "csv"), ("issuers", "csv"),
                       ("screen_evaluation", "csv"),
                       ("sample", "csv"), ("pool", "parquet")):
        if s.has(table):
            df = s.read(table)
            path = out / f"{table}.{fmt}"
            df.to_csv(path, index=False) if fmt == "csv" else df.to_parquet(path, index=False)
            written.append(path.name)
    for name in ("sample_report.json", "tasks_primary.json", "tasks_recheck.json", "tasks_practice.json"):
        src = s.dir / name
        if src.exists():
            (out / name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            written.append(name)
    print("wrote", ", ".join(written), "to", out)


def cmd_facilities(a):
    from .edgar import EdgarClient
    from .entities import attach_issuers, load_overrides, resolve
    from .exposure.facilities import load_facilities
    cfg = load_event(a.event)
    fac = load_facilities(a.ghgrp, cfg.facilities)
    names = sorted({p["name"] for ps in fac["parent_list"] for p in ps})
    tickers = EdgarClient().company_tickers()
    resolved = resolve(names, tickers, load_overrides(a.overrides))
    fac = attach_issuers(fac, resolved)
    s = _store(cfg, a.work)
    s.write("facilities_raw", fac)
    s.write("entity_resolution", resolved)
    print(f"{len(fac)} facilities, {fac['issuer_cik'].notna().sum()} assigned to SEC filers")
    print(resolved[resolved["status"] != "resolved"].to_string(index=False) or "all parents resolved")


def cmd_hazard(a):
    from .exposure.hazard import NoaaClient, facility_hazard
    cfg = load_event(a.event)
    s = _store(cfg, a.work)
    fac = s.read("facilities_raw")
    hz = facility_hazard(fac, cfg.hazard, cfg.window_start, cfg.window_end, NoaaClient())
    s.write("hazard", hz)
    print(hz[["facility_id", "stations_used", "days_beyond", "extreme_value", "baseline_extreme", "anomaly",
              "hazard_exposed"]].to_string(index=False))


def cmd_gas(a):
    from .exposure.gas import gas_exposure
    cfg = load_event(a.event)
    s = _store(cfg, a.work)
    fac = s.read("facilities_raw")
    g = gas_exposure(list(fac["facility_id"]), a.links, a.notices, a.prices, cfg.window_start, cfg.window_end,
                     a.spike_ratio)
    s.write("gas", g)
    print(f"{int(g['gas_exposed'].sum())} facilities gas-exposed; {int(g['linked'].sum())} have documented links")


def cmd_screen(a):
    from .exposure.screen import build_screens, watchlist
    cfg = load_event(a.event)
    s = _store(cfg, a.work)
    fac = s.read("facilities_raw")
    hz = s.read("hazard") if s.has("hazard") else None
    gas = s.read("gas") if s.has("gas") else None
    screened = build_screens(fac, hz, gas, cfg.snowfall_states_baseline)
    s.write("facilities", screened)
    w = watchlist(screened, a.screen, a.budget)
    issuers = w.dropna(subset=["issuer_cik"]).groupby(["issuer_cik", "issuer"]).size().reset_index()
    issuers = issuers.rename(columns={"issuer_cik": "cik"})[["cik", "issuer"]].assign(screen_group="watchlist")
    others = screened.dropna(subset=["issuer_cik"])
    others = others[~others["issuer_cik"].isin(issuers["cik"])].groupby(["issuer_cik", "issuer"]).size()
    controls = others.reset_index().rename(columns={"issuer_cik": "cik"})[["cik", "issuer"]].head(cfg.control_issuers)
    issuers = pd.concat([issuers, controls.assign(screen_group="control")], ignore_index=True)
    issuers["cik"] = issuers["cik"].astype(int)
    s.write("issuers", issuers)
    print(w[["facility_id", "name", "state", "issuer", f"score_{a.screen}"]].to_string(index=False))
    print("\nIssuers to collect:\n" + issuers.to_string(index=False))


def _check_holdout(cfg: EventConfig, s: Store, unlock: str | None):
    if cfg.role != "holdout" or not cfg.holdout_locked:
        return
    log = s.dir / "holdout_unlock.json"
    if log.exists():
        return
    if not unlock:
        sys.exit(f"{cfg.event_id} is a locked holdout. Finish development first, then rerun with "
                 f"--unlock-holdout \"<reason>\". The unlock is recorded permanently.")
    from .schema import schema_hash
    log.write_text(json.dumps({"unlocked_at": datetime.now(timezone.utc).isoformat(), "reason": unlock,
                               "rules_hash": codebook.rules_hash(), "schema_hash": schema_hash()}, indent=1))


def cmd_collect(a):
    from .candidates import collect_pool
    from .edgar import EdgarClient
    cfg = load_event(a.event)
    s = _store(cfg, a.work)
    _check_holdout(cfg, s, a.unlock_holdout)
    issuers = s.read("issuers")
    pool = collect_pool(cfg, issuers, EdgarClient())
    s.write("pool", pool)
    print(f"{len(pool)} candidate passages")
    print(pool.groupby(["issuer", "stratum"]).size().unstack(fill_value=0).to_string())


def cmd_sample(a):
    from .labelstudio import export_tasks
    from .sampling import balanced_sample
    cfg = load_event(a.event)
    s = _store(cfg, a.work)
    if s.has("sample") and not a.force:
        sys.exit("A sample already exists. It is frozen by design; use --force only before labelling starts.")
    sample, report = balanced_sample(s.read("pool"), cfg.sampling)
    s.write("sample", sample)
    (s.dir / "sample_report.json").write_text(json.dumps(report, indent=1, default=str))
    n1 = export_tasks(sample, cfg.name, s.dir / "tasks_primary.json")
    n2 = export_tasks(sample, cfg.name, s.dir / "tasks_recheck.json", only_recheck=True)
    print(json.dumps(report, indent=1, default=str))
    print(f"Label Studio tasks: {n1} primary, {n2} recheck (in {s.dir})")


def cmd_import_labels(a):
    from .labelstudio import import_annotations
    cfg = load_event(a.event)
    s = _store(cfg, a.work)
    amap = dict(x.split("=", 1) for x in a.annotator or [])
    anns = import_annotations(a.export, amap, default=a.as_)
    df = pd.DataFrame([{"passage_id": x.passage_id, "annotator": x.annotator, "annotation": x.model_dump_json()}
                       for x in anns])
    if s.has("gold"):  # replace only the annotators present in this export
        old = s.read("gold")
        df = pd.concat([old[~old["annotator"].isin(df["annotator"])], df], ignore_index=True)
    s.write("gold", df)
    print(df.groupby("annotator").size().to_string())


def _gold(s: Store, who: str):
    from .schema import PassageAnnotation
    df = s.read("gold")
    df = df[df["annotator"] == who]
    return {r.passage_id: PassageAnnotation.model_validate_json(r.annotation) for r in df.itertuples()}


def cmd_agreement(a):
    from .agreement import agreement
    cfg = load_event(a.event)
    s = _store(cfg, a.work)
    second = a.second
    if not s.has("gold") or (s.read("gold")["annotator"] == second).sum() == 0:
        sys.exit(f"No '{second}' labels imported yet. Import the second pass with --as {second}.")
    rep = agreement(_gold(s, "primary"), _gold(s, second))
    rep["comparison"] = f"primary vs {second}" + (" (same person, later pass)" if second == "recheck" else "")
    print(json.dumps(rep, indent=1))


def cmd_freeze(a):
    cfg = load_event(a.event)
    s = _store(cfg, a.work)
    print(json.dumps(s.freeze_gold(list(_gold(s, a.who).values()), s.read("sample"), a.who), indent=1))


def cmd_adjudicate(a):
    from .schema import PassageAnnotation
    cfg = load_event(a.event)
    s = _store(cfg, a.work)
    old = s.load_gold("primary", adjudicated=True)[a.passage]
    new = PassageAnnotation.model_validate_json(Path(a.new).read_text())
    rec = {"passage_id": a.passage, "old": old.model_dump(mode="json"), "new": new.model_dump(mode="json"),
           "reason": a.reason, "initials": a.initials, "at": datetime.now(timezone.utc).isoformat()}
    with open(s.dir / "adjudications.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print("recorded")


def cmd_run(a):
    from .llm import LLMClient
    from .predict import Prediction, keyword_method, rule_checks, verified, zero_shot
    cfg = load_event(a.event)
    s = _store(cfg, a.work)
    if not (s.dir / "gold_lock_primary.json").exists():
        sys.exit("Freeze the primary labels before running any model (stormlens freeze --who primary).")
    sample = s.read("sample")
    client = None if a.method == "keyword" else LLMClient(a.provider, a.model, a.base_url)
    tag = a.method if a.method == "keyword" else f"{a.method}:{a.provider}:{a.model}"
    preds = []
    for r in sample.itertuples():
        if a.method == "keyword":
            p = keyword_method(r.passage_id, r.issuer, cfg.name, r.text, cfg.names)
        elif a.method == "zero_shot_masked":
            p = zero_shot(client, r.passage_id, r.issuer, cfg.name, r.text, masked=True)
        else:
            p = zero_shot(client, r.passage_id, r.issuer, cfg.name, r.text)
            if a.method == "zero_shot_rules":
                p = rule_checks(p, r.text)
            elif a.method == "verified":
                p = verified(client, p, r.issuer, cfg.name, r.text)
        p = Prediction(**{**p.__dict__, "method": tag})
        preds.append(p.to_record())
        print(f"{r.passage_id}: {p.label.value if p.label else 'ERROR'} {len(p.claims)} claims"
              f"{' ' + p.error if p.error else ''}")
    df = pd.DataFrame(preds)
    if s.has("predictions"):
        old = s.read("predictions")
        df = pd.concat([old[old["method"] != tag], df], ignore_index=True)
    s.write("predictions", df)


def _preds(s: Store, method: str):
    from .predict import Prediction
    df = s.read("predictions")
    df = df[df["method"] == method]
    return {r["passage_id"]: Prediction.from_record(r) for r in df.to_dict("records")}


def cmd_evaluate(a):
    from . import tracking
    from .evaluate import evaluate
    cfg = load_event(a.event)
    s = _store(cfg, a.work)
    gold = s.load_gold("primary", adjudicated=a.adjudicated)
    sample = s.read("sample")
    methods = a.method or sorted(s.read("predictions")["method"].unique())
    rows, errs = [], []
    Path("reports").mkdir(exist_ok=True)
    for m in methods:
        if "masked" in m:
            probe = masked_probe(_preds(s, m), sample)
            Path(f"reports/{cfg.event_id}_{m.replace(':', '_').replace('/', '_')}.json").write_text(
                json.dumps(probe, indent=1, default=str))
            print(f"{m}: memorization probe -> {probe['numeric_claims_on_masked_text']} numeric claims produced "
                  f"from {probe['passages']} digit-masked passages (inspect reports/ before calling any a memory error)")
            continue
        sample_m = sample
        with tracking.run(a.mlflow, f"stormlens-{cfg.event_id}", m,
                          {"method": m, "rules_hash": codebook.rules_hash(), "adjudicated": a.adjudicated}) as run:
            rep = evaluate(gold, _preds(s, m), sample_m, reps=a.reps)
            tracking.log_report(run, rep)
        rep["reference"] = "adjudicated" if a.adjudicated else "original"
        rows.append({"method": m, "report": rep})
        errs += [{"method": m, **e} for e in rep["errors"]]
        o = rep["overall"]
        print(f"{m}: critical-error claim rate {o['critical_error_claim_rate']}, claim P/R "
              f"{o['claim_precision']}/{o['claim_recall']}, 95% CI (issuer bootstrap) {o['ci95']}")
        Path(f"reports/{cfg.event_id}_{m.replace(':', '_').replace('/', '_')}.json").write_text(
            json.dumps(rep, indent=1, default=str))
    s.write("evaluation", pd.DataFrame(rows))
    s.write("errors", pd.DataFrame(errs))


def masked_probe(preds: dict, sample: pd.DataFrame) -> dict:
    """Digits are hidden, so any numeric value a model returns came from number words or from memory."""
    from .text import mask_numbers
    texts = sample.set_index("passage_id")["text"].map(mask_numbers).to_dict()
    hits = []
    for pid, p in preds.items():
        for c in p.claims:
            if c.value is not None:
                hits.append({"passage_id": pid, "value": str(c.value), "unit": c.unit.value,
                             "evidence": texts[pid][c.evidence_start:c.evidence_end]})
        for u in p.ungrounded:
            if u.get("value") is not None:
                hits.append({"passage_id": pid, "value": u["value"], "unit": u.get("unit"), "evidence": None,
                             "note": "ungrounded quote"})
    return {"passages": len(preds), "numeric_claims_on_masked_text": len(hits), "items": hits}


def cmd_dossier(a):
    from .dossier import build_dossier, compare_dossiers
    cfg = load_event(a.event)
    s = _store(cfg, a.work)
    sample = s.read("sample").set_index("passage_id")
    gold = s.load_gold("primary")

    def rows(source: dict, label: str):
        out = []
        for pid, ann in source.items():
            for c in ann.claims:
                if c.certainty.value != "expected":
                    out.append({"source": label, "cik": int(sample.at[pid, "cik"]), "issuer": sample.at[pid, "issuer"],
                                "filed": pd.Timestamp(sample.at[pid, "filed"]).date(), "passage_id": pid,
                                "accession": sample.at[pid, "accession"], "doc_type": sample.at[pid, "doc_type"],
                                "claim": c})
        return pd.DataFrame(out)

    g = rows(gold, "gold")
    gold_fx = build_dossier(g)
    pred = rows(_preds(s, a.method), a.method)
    pred_fx = build_dossier(pred) if not pred.empty else []
    dates = sorted(set(g["filed"]))
    report = compare_dossiers(gold_fx, pred_fx, dates)
    both = pd.concat([g, pred], ignore_index=True)
    both["claim"] = both["claim"].map(lambda c: c.model_dump_json())
    s.write("dossier_claims", both)
    print(json.dumps(report, indent=1, default=str))


def cmd_screen_eval(a):
    from .exposure.screen import evaluate_screens
    cfg = load_event(a.event)
    s = _store(cfg, a.work)
    fac = s.read("facilities")
    outcomes = pd.read_csv(a.outcomes, dtype=str)  # facility_id, affected (yes/no), evidence_passage_id
    affected = set(outcomes[outcomes["affected"].str.lower() == "yes"]["facility_id"])
    fac["reported_impact"] = fac["facility_id"].isin(affected)
    s.write("facilities", fac)
    issuers = set(fac[fac["reported_impact"]]["issuer_cik"].dropna().astype(int))
    res = evaluate_screens(fac, affected, issuers, a.budget)
    s.write("screen_evaluation", res)
    print(res.to_string(index=False))


def cmd_dashboard(a):
    cfg = load_event(a.event)
    from .dashboard import create_app
    create_app(str(_store(cfg, a.work).path), cfg.name).run(debug=False, port=a.port)


def main(argv=None):
    p = argparse.ArgumentParser(prog="stormlens", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", default="work", help="working directory for per-event stores")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, event=True, **kw):
        sp = sub.add_parser(name, **kw)
        if event:
            sp.add_argument("--event", required=True, help="configs/events/<event>.yaml")
        sp.set_defaults(fn=fn)
        return sp

    add("codebook", cmd_codebook, event=False, help="render docs/CODEBOOK.md and labelstudio/config.xml")
    sp = add("demo", cmd_demo, event=False, help="build the FICTIONAL offline demo")
    sp.add_argument("--config", default="configs/events/demo_fictional.yaml")
    sp = add("epa-facilities", cmd_epa_facilities, event=False,
             help="build the facility CSV from EPA's summary workbook + reported parent companies file")
    sp.add_argument("--summary", required=True, help="Summary GHG Data <year> (xlsx)")
    sp.add_argument("--parents", required=True, help="Reported Parent Companies (xlsb)")
    sp.add_argument("--year", type=int, required=True)
    sp.add_argument("--out", required=True)
    sp = add("export", cmd_export, help="write the event dataset as CSV/Parquet/JSON files")
    sp.add_argument("--out", default=None)
    sp = add("facilities", cmd_facilities, help="load EPA GHGRP facilities and resolve owners to SEC filers")
    sp.add_argument("--ghgrp", required=True)
    sp.add_argument("--overrides", default="data/reference/entity_overrides.yaml")
    add("hazard", cmd_hazard, help="observed hazard at each facility from GHCN-Daily stations")
    sp = add("gas", cmd_gas, help="gas-supply exposure from curated links, notices and hub prices")
    sp.add_argument("--links", default="data/templates/facility_gas_links.csv")
    sp.add_argument("--notices", default="data/templates/pipeline_notices.csv")
    sp.add_argument("--prices", default="data/templates/hub_prices.csv")
    sp.add_argument("--spike-ratio", type=float, default=5.0)
    sp = add("screen", cmd_screen, help="rank facilities and choose watchlist + control issuers")
    sp.add_argument("--screen", default="hazard_plus_gas", choices=["snowfall_state", "hazard", "hazard_plus_gas"])
    sp.add_argument("--budget", type=int, default=12)
    sp = add("collect", cmd_collect, help="download filings and build the candidate passage pool")
    sp.add_argument("--unlock-holdout", default=None)
    sp = add("sample", cmd_sample, help="draw the balanced sample and write Label Studio tasks")
    sp.add_argument("--force", action="store_true")
    sp = add("import-labels", cmd_import_labels, help="import a Label Studio JSON export")
    sp.add_argument("--export", required=True)
    sp.add_argument("--as", dest="as_", choices=["primary", "recheck", "peer"], default=None,
                    help="which label set this export is: primary (first pass), recheck (your later second pass "
                         "of the recheck subset), or peer (a second annotator, if you ever have one)")
    sp.add_argument("--annotator", nargs="*", help="alternatively map Label Studio user ids: 1=primary 2=peer")
    sp = add("agreement", cmd_agreement, help="consistency between your first and second pass (or two annotators)")
    sp.add_argument("--second", default="recheck", choices=["recheck", "peer"])
    sp = add("freeze", cmd_freeze, help="lock a set of human labels before any model runs")
    sp.add_argument("--who", default="primary", choices=["primary", "recheck", "peer"])
    sp = add("adjudicate", cmd_adjudicate, help="record a reviewed label change (original lock is kept)")
    sp.add_argument("--passage", required=True)
    sp.add_argument("--new", required=True, help="JSON file with the corrected PassageAnnotation")
    sp.add_argument("--reason", required=True)
    sp.add_argument("--initials", required=True)
    sp = add("run", cmd_run, help="run one extraction method over the frozen sample")
    sp.add_argument("--method", required=True,
                    choices=["keyword", "zero_shot", "zero_shot_rules", "verified", "zero_shot_masked"])
    sp.add_argument("--provider", default="openai", choices=["openai", "anthropic"])
    sp.add_argument("--model", default="")
    sp.add_argument("--base-url", default=None)
    sp = add("evaluate", cmd_evaluate, help="score methods against the frozen gold labels")
    sp.add_argument("--method", nargs="*")
    sp.add_argument("--adjudicated", action="store_true")
    sp.add_argument("--mlflow", action="store_true")
    sp.add_argument("--reps", type=int, default=2000)
    sp = add("dossier", cmd_dossier, help="Level 2: per-company record over time, gold vs one method")
    sp.add_argument("--method", required=True)
    sp = add("screen-eval", cmd_screen_eval, help="compare exposure screens against reported impacts")
    sp.add_argument("--outcomes", required=True, help="CSV: facility_id, affected (yes/no), evidence_passage_id")
    sp.add_argument("--budget", type=int, nargs="+", default=[5, 10, 15])
    sp = add("dashboard", cmd_dashboard, help="open the Dash app for an event")
    sp.add_argument("--port", type=int, default=8050)
    a = p.parse_args(argv)
    if a.cmd == "run" and a.method != "keyword" and not a.model:
        p.error("--model is required for LLM methods")
    a.fn(a)


if __name__ == "__main__":
    main()
