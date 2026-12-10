"""Dash app built from the pipeline's own outputs (not a hand-written case study).

Tabs: Exposure (map + screen comparison), Company timeline (what was known as of each date, with the
evidence highlighted), Evaluation (investor-critical errors by method, drill-down to passages).
"""
from __future__ import annotations

import json
from datetime import date

import duckdb
import pandas as pd

from .dossier import as_of, build_dossier
from .schema import Claim

SEVERITY_COLORS = {"critical": "#b3261e", "major": "#c77700", "minor": "#7a7a7a"}


def _load(db_path: str) -> dict[str, pd.DataFrame]:
    con = duckdb.connect(db_path, read_only=True)
    names = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    data = {n: con.execute(f'SELECT * FROM "{n}"').df() for n in names}
    con.close()
    return data


def _highlight(text: str, spans: list[tuple[int, int, str]]):
    from dash import html
    parts, pos = [], 0
    for s, e, color in sorted(spans):
        if s < pos:
            continue
        parts.append(text[pos:s])
        parts.append(html.Mark(text[s:e], style={"backgroundColor": color, "color": "white", "padding": "0 2px"}))
        pos = e
    parts.append(text[pos:])
    return html.P(parts, style={"lineHeight": "1.6"})


def create_app(db_path: str, title: str):
    import plotly.express as px
    from dash import Dash, Input, Output, dash_table, dcc, html

    d = _load(db_path)
    passages = d.get("passages", d.get("sample", pd.DataFrame()))
    fictional = "provenance" in passages and passages["provenance"].astype(str).str.contains("FICTIONAL").any()
    app = Dash(__name__, title=f"stormlens · {title}")

    banner = html.Div("FICTIONAL DEMO DATA: invented companies, plants, numbers and model outputs.",
                      style={"background": "#fff3cd", "padding": "8px 12px", "fontWeight": 600}) if fictional else None

    # ---- exposure tab --------------------------------------------------------
    fac = d.get("facilities", pd.DataFrame())
    exposure_children = [html.P("No facilities table yet. Run `stormlens screen`.")]
    if not fac.empty:
        fac = fac.copy()
        fac["reported_impact"] = fac.get("reported_impact", False)
        fac["status"] = fac.apply(lambda r: ("reported impact" if r.get("reported_impact") else "no reported impact")
                                  + (" · gas-exposed" if r.get("gas_exposed") else ""), axis=1)
        fig = px.scatter_geo(fac, lat="latitude", lon="longitude", color="status", scope="usa",
                             hover_name="name", size=fac["days_beyond"].astype(float).clip(lower=0) + 4,
                             hover_data={"issuer": True, "state": True, "days_beyond": True, "latitude": False,
                                         "longitude": False})
        fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), legend_title_text="")
        exposure_children = [html.H3("Modelled exposure vs. reported impact"), dcc.Graph(figure=fig)]
        se = d.get("screen_evaluation")
        if se is not None and not se.empty:
            se = se.copy()
            se["missed_facilities"] = se["missed_facilities"].astype(str)
            exposure_children += [html.H4("Screens at equal review budgets"),
                                  dash_table.DataTable(se.to_dict("records"), page_size=12,
                                                       style_cell={"fontFamily": "sans-serif", "fontSize": 13})]

    # ---- timeline tab --------------------------------------------------------
    dc = d.get("dossier_claims", pd.DataFrame())
    gold_rows = dc[dc["source"] == "gold"].copy() if not dc.empty else dc
    if not gold_rows.empty:
        gold_rows["claim"] = gold_rows["claim"].map(Claim.model_validate_json)
        gold_rows["filed"] = pd.to_datetime(gold_rows["filed"]).dt.date
        effects = build_dossier(gold_rows)
        issuers = sorted(gold_rows["issuer"].unique())
        dates = sorted(gold_rows["filed"].unique())
    else:
        effects, issuers, dates = [], [], []
    text_by_pid = passages.set_index("passage_id")["text"].to_dict() if not passages.empty else {}

    timeline = html.Div([
        html.H3("What investors could know, as of each disclosure date"),
        dcc.Dropdown(issuers, issuers[0] if issuers else None, id="issuer", clearable=False),
        dcc.Slider(0, max(0, len(dates) - 1), 1, value=max(0, len(dates) - 1), id="asof",
                   marks={i: str(x) for i, x in enumerate(dates)}),
        html.Div(id="timeline-body"),
    ]) if effects else html.P("No gold claims yet.")

    # ---- evaluation tab ------------------------------------------------------
    ev = d.get("evaluation", pd.DataFrame())
    errs = d.get("errors", pd.DataFrame())
    eval_children = [html.P("No evaluation yet. Run `stormlens evaluate`.")]
    methods = []
    if not ev.empty:
        summary = []
        for r in ev.itertuples():
            o = json.loads(r.report)["overall"]
            ci = (o.get("ci95") or {}).get("critical_error_claim_rate") or [None, None]
            summary.append({"method": r.method, "critical_error_claim_rate": o["critical_error_claim_rate"],
                            "ci_low": ci[0], "ci_high": ci[1], "claim_precision": o["claim_precision"],
                            "claim_recall": o["claim_recall"], "label_accuracy": o["label_accuracy"]})
        sm = pd.DataFrame(summary).sort_values("critical_error_claim_rate")
        methods = list(sm["method"])
        bar = px.bar(sm, x="method", y="critical_error_claim_rate",
                     error_y=sm["ci_high"] - sm["critical_error_claim_rate"],
                     error_y_minus=sm["critical_error_claim_rate"] - sm["ci_low"],
                     title="Share of predicted claims with an investor-critical error (95% CI, issuer bootstrap)")
        children = [dcc.Graph(figure=bar)]
        if not errs.empty:
            crit = errs[errs["severity"] == "critical"]
            counts = crit.groupby(["method", "error"]).size().reset_index(name="n")
            stack = px.bar(counts, x="method", y="n", color="error", category_orders={"method": methods},
                           title="Investor-critical errors by type (major and minor errors: see drill-down)")
            children.append(dcc.Graph(figure=stack))
        children += [html.H4("Drill down"), dcc.Dropdown(methods, methods[0], id="method", clearable=False),
                     html.Div(id="errors-body")]
        eval_children = children

    app.layout = html.Div([
        banner, html.H2(f"stormlens · {title}"),
        dcc.Tabs([dcc.Tab(label="Exposure", children=exposure_children),
                  dcc.Tab(label="Company timeline", children=[timeline]),
                  dcc.Tab(label="Evaluation", children=eval_children)]),
    ], style={"maxWidth": "1100px", "margin": "0 auto", "fontFamily": "sans-serif"})

    if effects:
        @app.callback(Output("timeline-body", "children"), Input("issuer", "value"), Input("asof", "value"))
        def _timeline(issuer, idx):
            return render_timeline(effects, gold_rows, text_by_pid, issuer, dates[idx])

    if methods:
        @app.callback(Output("errors-body", "children"), Input("method", "value"))
        def _errors(method):
            return render_errors(errs, d.get("predictions"), text_by_pid, method)

    return app


def render_timeline(effects, gold_rows: pd.DataFrame, text_by_pid: dict, issuer: str, when: date):
    from dash import html
    cik = int(gold_rows[gold_rows["issuer"] == issuer]["cik"].iloc[0])
    view = as_of(effects, cik, when)
    items = []
    for e in view["effects"]:
        c = e.claim
        val = "" if c.value is None else f"{format(c.value, 'f')} {c.unit.value}"
        where = f" · {c.facility}" if c.facility else ""
        head = (f"{c.direction.value.upper()} · {c.cause.value} · {c.scope.value} {val}{where} · "
                f"{c.certainty.value} · first known {e.first_known}")
        restated = [r for r in e.restatements if r["filed"] <= when]
        text = text_by_pid.get(e.first_source, "")
        items.append(html.Div([
            html.B(head),
            html.Div(f"restated {len(restated)} time(s) later (same effect; not added again)") if restated else None,
            _highlight(text, [(c.evidence_start, c.evidence_end, "#1b7f5c")]),
        ], style={"borderLeft": "4px solid #1b7f5c", "paddingLeft": "10px", "margin": "10px 0"}))
    net = view["net"]
    net_line = (f"Company-wide net effect disclosed: {net.claim.direction.value} "
                f"{'' if net.claim.value is None else format(net.claim.value, 'f') + ' ' + net.claim.unit.value}"
                if net else "Company-wide net effect: not disclosed. Components are shown; do not add them up.")
    return html.Div([html.P(html.B(net_line)), *items])


def render_errors(errs: pd.DataFrame, preds: pd.DataFrame | None, text_by_pid: dict, method: str):
    from dash import html
    sub = errs[errs["method"] == method]
    if sub.empty:
        return html.P("No errors recorded for this method.")
    blocks = []
    pred_rows = {}
    if preds is not None and not preds.empty:
        for r in preds[preds["method"] == method].itertuples():
            pred_rows[r.passage_id] = json.loads(r.claims)
    for pid, g in sub.groupby("passage_id"):
        claims = pred_rows.get(pid, [])
        spans = []
        for e in g.itertuples():
            k = e.pred_claim
            if k is not None and not pd.isna(k) and int(k) < len(claims):
                c = claims[int(k)]
                spans.append((c["evidence_start"], c["evidence_end"], SEVERITY_COLORS[e.severity]))
        blocks.append(html.Div([
            html.B(pid), html.Ul([html.Li(f"{e.severity}: {e.error}" + (f" ({e.detail})" if e.detail else ""),
                                          style={"color": SEVERITY_COLORS[e.severity]}) for e in g.itertuples()]),
            _highlight(text_by_pid.get(pid, ""), spans)], style={"margin": "12px 0"}))
    return html.Div(blocks)
