# Templates for curated inputs

| File | Used by | Rule |
|---|---|---|
| `facility_gas_links.csv` | `stormlens gas` | Pipeline/LDC and pricing hub serving each facility, from records dated **before** the event (`link_as_of` < event start), e.g. state utility filings, pipeline interconnect lists, company 10-Ks from the prior year. |
| `pipeline_notices.csv` | `stormlens gas` | Market-side notices only (pipeline electronic bulletin boards: force majeure, curtailment, OFO, critical day). `notice_type` in force_majeure / curtailment / operational_flow_order / critical_day. |
| `hub_prices.csv` | `stormlens gas` | Daily hub prices from a price assessment or EIA (e.g. EIA reported ONEOK OGT averaging $1,192/MMBtu on 17 Feb 2021). Include ~30 pre-event days for the baseline. |
| `facility_outcomes.csv` | `stormlens screen-eval` | Gold facility outcomes, filled from the frozen gold labels: `affected` = yes when a gold claim reports an actual effect at that facility. |

Leakage rule: a company's own statement that "our supplier declared force majeure" is an outcome. It goes in
the gold labels, never into these screen inputs.
