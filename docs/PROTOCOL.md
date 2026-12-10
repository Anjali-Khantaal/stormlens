# Study protocol (written before any labels or model runs)

Version 3.0 · schema 3.0 · the rules hash is printed by `stormlens codebook` and stored in every gold lock.

## Question

When an AI system reads company disclosures after an extreme-weather event, how often does it give an
investor a **materially misleading** picture, even when it copies the numbers correctly? Can a simple
verification step reduce that, and how well does modelled physical exposure predict which companies
later report an impact?

## Research questions and hypotheses

| | Question | Primary measure | Hypothesis |
|---|---|---|---|
| RQ1 | How often do LLM extractions contain investor-critical errors? | Share of predicted claims with ≥1 critical error (taxonomy below), 95% CI by issuer-cluster bootstrap | Zero-shot rate is materially above zero even when field-level number accuracy is high |
| RQ2 | Does verification reduce critical errors without losing recall? | Change in critical-error rate and claim recall: `zero_shot` → `zero_shot_rules` → `verified` | Each step lowers the critical-error rate; recall drops by less than the error rate |
| RQ3 | Do Level-2 records (per company, over time) double count or misstate what was known when? | Double-counted effects; effect recall as of each disclosure date; first-known lag | Restated year-to-date figures cause double counting without explicit de-duplication |
| RQ4 | Does modelled exposure predict reported impact? | Facility and issuer recall at equal review budgets: snowfall-state vs station hazard vs hazard + gas supply | Gas-supply links recover affected plants that weather-only screens miss |

## Investor-critical errors (headline taxonomy)

`sign_error` · `component_as_net` · `net_fabricated` · `market_price_as_company` · `forecast_as_realized` ·
`other_period_as_event` · `generic_risk_as_realized` · `unsupported_number` · `ungrounded_evidence`.
Major (`wrong_value`, `wrong_unit`, `wrong_cause`, `missed_claim`, `spurious_claim`, `invalid_claim`) and
minor errors are reported separately. Definitions live in `src/stormlens/evaluate.py`.

## Data

* **Events.** Development: Winter Storm Uri (Feb 2021), nitrogen fertilizer producers (EPA GHGRP Subpart G).
  Holdout: Hurricane Beryl (Jul 2024), Texas/Louisiana power, refining and chemicals. The holdout config is
  frozen and locked in code; unlocking is logged with a reason, timestamp and the rules/schema hashes.
* **Facilities and hazard.** EPA GHGRP 2020 summary + reported parent companies (Subpart G). Hazard per plant
  from up to 3 GHCN-Daily stations within 60 km: days with Tmin ≤ -12 C in 10–20 Feb 2021 and the window
  minimum's departure from its 2011–2020 median. Exposed = ≥2 such days and ≥8 C colder than baseline. The
  anomaly matters: Iowa and Nebraska plants see -20 C most winters.
* **Issuers.** Watchlist issuers from the exposure screen plus `control_issuers` same-sector filers outside it.
* **Documents.** 8-K (EX-99.x), 10-Q, 10-K, 6-K, 40-F filed between `disclosure_start` and `disclosure_end`,
  all sections. User-supplied transcripts may be added with provenance.
* **Sample.** A 40-passage pilot, extendable by re-running the sampler with a larger size before labelling.
  Deterministic, stratified by lexical proxy strata (≈50% likely impacts, ≈35% deliberate hard
  negatives of four kinds, ≈15% background), issuer cap 30%, round-robin over document types. Shortfalls are
  reported, never padded. Proxy strata are not labels. Every paragraph that names or describes the event is a
  candidate (likely impact, or market price when it only quotes a price), so no wording of an effect or a
  no-effect statement is excluded by the selection rules. Same-day duplicate paragraphs (one text in several
  exhibits) are collapsed; repeats in later filings are kept because they are restatements. Known challenge
  passages may be added as flagged anchors; they are scored separately and excluded from headline metrics.

## Annotation

One annotator (the author) labels every sampled passage in Label Studio with the generated codebook, after a
6-passage calibration round on passages outside the sample. Labels are frozen (hash-locked with the rules and
schema hashes) **before any model runs**. Reliability is measured by a blind recheck: a stratified 20% subset
(9 passages in the 40-passage pilot) is relabelled at least one day after the first pass, in a shuffled order, without access to the
first-pass labels; test-retest agreement (kappa, per-class specific agreement, claim-level F1, offset
agreement) is reported. Disagreements surfaced by a model cross-check may lead to adjudications, logged with
reason and initials; original and adjudicated scores are both reported. A second annotator can be added later
with `--as peer` without changing anything else.

## Methods compared

`keyword` (floor) · `zero_shot` (structured output) · `zero_shot_rules` (deterministic checks) ·
`verified` (rules + LLM critic). Temperature 0; prompts and schema are hashed; responses cached. Two model
families where possible. `zero_shot_masked` (digits hidden) probes memorization: any numeric value it
returns is inspected before being called a memory effect.

## Analysis

Cluster bootstrap over issuers (2,000 resamples) for intervals; results by stratum, issuer and document type.
With few issuers the intervals are wide; this is a pilot and is reported as such. No parameter (hazard
threshold, sampling mix, prompts) is tuned on the holdout.

## Known limitations

A single annotator: test-retest agreement shows consistency, not that a different person would agree.
Proxy strata depend on English lexical cues. Facility-level outcomes are only available where filings name
plants. GHGRP covers facilities above its reporting threshold. Pre-event gas-supply links must be curated by
hand. Uri is famous and probably in model training data; Beryl (2024) may be too.
