# Winter Storm Uri development dataset (built 10 Dec 2026)

Built with `stormlens` from public sources only. **No labels yet**: the passages are a balanced sample
to be annotated; the proxy strata are sampling devices, not answers.

## How it was built

| Step | Source | Result |
|---|---|---|
| Facilities | EPA GHGRP *Summary GHG Data 2020* (as of 7 Aug 2021) + *Reported Parent Companies* (reporting year 2020); Subpart G (ammonia manufacturing) | 29 US ammonia plants with coordinates and owners |
| Owners → SEC filers | SEC `company_tickers.json` + `data/reference/entity_overrides.yaml` | 16 plants at 6 SEC filers; 13 plants private or foreign-listed (Koch, Dyno Nobel, OCI, ...) |
| Hazard | NOAA GHCN-Daily, up to 3 stations within 60 km per plant; daily minimum temperature 10–20 Feb 2021 vs the same window in 2011–2020 | `hazard.csv`: days at or below -12 C, window minimum, 10-year baseline, anomaly. Exposed = 2+ days and at least 8 C colder than baseline |
| Gas-supply layer | not yet curated (see `data/templates/README.md`) | empty, so `hazard_plus_gas` = `hazard` for now |
| Screen | top 12 plants by anomaly; issuers on the watchlist + remaining same-sector filers as controls | watchlist: CF Industries, CVR Partners, LSB Industries, Nutrien; controls: Mosaic, AdvanSix |
| Filings | EDGAR: 8-K (incl. EX-99.x), 10-Q, 10-K, 6-K, 40-F filed 10 Feb – 15 Nov 2021 | `pool.parquet`: 8,654 de-duplicated paragraphs (12–250 words, prose) |
| Sample | deterministic, seed `uri-2021-v3` | `sample.csv`: 40-passage pilot + 1 flagged anchor; 9 flagged for the blind recheck |

## Files

| File | Contents |
|---|---|
| `facilities.csv` | plants, owners, SEC filer, hazard columns, screen scores, `reported_impact` (draft) |
| `hazard.csv` | per-plant station results (`station_detail` lists stations and distances) |
| `entity_resolution.csv` | each owner name, matched CIK, method, status |
| `issuers.csv` | issuers collected and whether watchlist or control |
| `pool.parquet` | every candidate paragraph with filing metadata, section and proxy stratum |
| `sample.csv` | the 41 passages to label (`anchor`, `recheck` flags) |
| `sample_report.json` | targets vs achieved per stratum, issuer and document-type counts |
| `tasks_primary.json` | Label Studio import file for the first pass (all 41) |
| `tasks_recheck.json` | the 9-passage recheck, in a shuffled order, for a second pass at least a day later |
| `tasks_practice.json` | 6 passages from outside the sample for the calibration round (never scored) |
| `practice_answer_key.md` | answers and reasons for the 6 practice passages; read after labelling them |
| `facility_outcomes_draft.csv` | facility outcomes for the screen comparison: 2 filled from verified LSB facts, the rest to fill from frozen labels |
| `screen_evaluation.csv` | screen comparison using the draft outcomes (preliminary; false alerts are not meaningful until outcomes are complete) |

## Sample composition (pilot)

| Proxy stratum | Target | Achieved | Pool |
|---|---|---|---|
| likely_impact | 20 | 20 | 122 |
| hn_market_price | 4 | 4 | 140 |
| hn_unrelated_offset | 4 | 4 | 236 |
| hn_generic_risk | 3 | 3 | 60 |
| hn_other_period | 3 | 3 | 18 |
| background | 6 | 6 | 8,078 |

Issuers: CF 13 (12, the 30% cap, plus the anchor), LSB 7, Mosaic 6, Nutrien 6, CVR Partners 5, AdvanSix 4.

**Selection audit.** Every paragraph in the pool that names or describes the storm (98 in all) is in a
candidate pile: 94 in `likely_impact`, 4 storm-driven market-price quotes in `hn_market_price`. An earlier
rule, based on impact verbs, had left some of them in `background` (for example "Winter Storm Uri, which
negatively impacted shipments" and "our Cherokee Facility was not materially impacted by the extreme cold
weather"); it was replaced before any labelling.

To extend the study, raise `sampling.size` in `configs/events/uri_2021.yaml` and run
`stormlens sample --event configs/events/uri_2021.yaml --force` **before** labelling the new passages (the
pool already holds every candidate paragraph).

## Things to know before labelling

* CF supplies the most passages because it disclosed the most. Nutrien's filings in
  the window never mention the storm (its Borger, Texas plant was in the cold anomaly), so its passages
  are all negatives. That is a finding, not a bug: exposure without disclosure.
* 15 of the 20 likely-impact passages mention the cold or the storm explicitly; the rest are hard cases
  (industry-wide effects, multi-cause statements, other storms such as Hurricane Ida).
* The anchor (the Henry Hub $23.61 passage) is reported separately from the headline metrics.
* All reference facts in `data/reference/uri_2021_reference_facts.yaml` except one (CF slide deck) were
  found verbatim in the collected filings.
