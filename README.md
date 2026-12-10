# stormlens

**Linking extreme-weather events to company disclosures, and measuring when AI extraction misleads investors.**

An AI can copy "$112 million" from a filing perfectly and still mislead: by presenting a gain on gas
contracts as the storm's overall effect, by reporting a hub price as the company's cost, or by adding a
first-quarter figure to the six-month figure that already contains it. This project measures those
**investor-critical errors**, tests whether a verification step reduces them, builds a de-duplicated record
of what was known about each company as of each date, and compares modelled physical exposure with the
impacts companies actually reported.

Research questions, hypotheses and the analysis plan: [docs/PROTOCOL.md](docs/PROTOCOL.md).
Annotation rules (identical for humans and models): [docs/CODEBOOK.md](docs/CODEBOOK.md).
How to label in practice: [docs/LABELLING_GUIDE.md](docs/LABELLING_GUIDE.md).

## Status (10 Dec 2026)

| Component | Status |
|---|---|
| Schema, codebook, Label Studio config | Built and tested |
| Uri exposure screen: 29 EPA ammonia plants, owners matched to 6 SEC filers, NOAA station cold anomaly | **Run on real data** (`data/uri_2021/`) |
| Uri filings and balanced sample: 8,654 candidate paragraphs from 6 issuers, 40-passage pilot sample + 1 anchor (extendable from the same pool) | **Run on real data**; Label Studio tasks ready |
| Gas-supply layer | Built and tested; **inputs not yet curated** |
| Extraction methods (keyword, zero-shot, rules, LLM critic) for OpenAI-compatible and Anthropic APIs | Built and tested with mocked responses; **no real model evaluated yet** |
| Evaluation (error taxonomy, cluster bootstrap), Level-2 dossier, screen comparison | Built and tested |
| Dashboard | Built; runs on the fictional demo and on the Uri exposure data |
| Uri labels | **Not started.** Single annotator with a blind recheck of 9 passages; 6 practice passages with an answer key. 13 of 14 reference facts verified verbatim in the collected filings |
| Beryl holdout | Configured and locked; no filings opened |

There are no extraction results yet. Early, unlabelled observations from the Uri screen:

* The station-anomaly screen flags LSB's El Dorado (Arkansas) plant, which reported a force-majeure gas
  cut, while the old snowfall-state screen misses it (Arkansas had no snowfall heading in the bulletin).
* Nutrien's Borger (Texas) plant was in the cold anomaly, but Nutrien's filings in the window never mention
  the storm: modelled exposure without disclosure.
* These rest on two verified facility outcomes; the full comparison needs the frozen labels.

The numbers in the demo are fictional.

## Quickstart

```sh
uv venv && uv pip install -e ".[dev]"        # or: pip install -e ".[dev]"
pytest -q                                    # 38 tests, offline
stormlens codebook                           # regenerate docs/CODEBOOK.md and labelstudio/config.xml
stormlens demo                               # FICTIONAL end-to-end demo (no network, no API key)
stormlens dashboard --event configs/events/demo_fictional.yaml   # http://127.0.0.1:8050
```

## Using the published Uri dataset

`data/uri_2021/` holds the full dataset. On a fresh copy of the repository, the first `stormlens` command
for the event loads it into a local store, so labelling and evaluation need no network access. To label,
follow [docs/LABELLING_GUIDE.md](docs/LABELLING_GUIDE.md).

## Rebuilding an event from the sources

```sh
export SEC_USER_AGENT="Your Name your@email"        # SEC fair-access requirement
E=configs/events/uri_2021.yaml

# 1. Exposure: facilities -> SEC filers, observed hazard, gas supply, ranked screen
#    EPA files (https://www.epa.gov/ghgreporting/data-sets and the archive page):
#    "Summary GHG Data 2020 (xlsx)" and "Reported Parent Companies (xlsb)"
stormlens epa-facilities --summary ghgp_data_2020.xlsx --parents ghgp_data_parent_company.xlsb \
    --year 2020 --out data/reference/ghgrp_2020_facilities.csv
stormlens facilities --event $E --ghgrp data/reference/ghgrp_2020_facilities.csv
stormlens hazard --event $E                     # NOAA stations; 10-year baseline anomaly
stormlens gas --event $E --links my_links.csv --notices my_notices.csv --prices my_prices.csv
stormlens screen --event $E --screen hazard_plus_gas --budget 12

# 2. Documents and a balanced sample
stormlens collect --event $E
stormlens sample --event $E                    # writes Label Studio tasks to work/uri_2021/
stormlens export --event $E                    # plain-file copy of the dataset in data/uri_2021/

# 3. Labels in Label Studio (docs/LABELLING_GUIDE.md); freeze BEFORE any model runs
pip install -e ".[annotation]" && label-studio start
stormlens import-labels --event $E --export first_pass_export.json --as primary
stormlens freeze --event $E --who primary
# a day or more later: relabel the 9-passage recheck subset blind, then
stormlens import-labels --event $E --export recheck_export.json --as recheck
stormlens agreement --event $E            # test-retest consistency of the labels

# 4. Methods and evaluation
stormlens run --event $E --method keyword
stormlens run --event $E --method zero_shot --provider openai --model <model>       # or --provider anthropic
stormlens run --event $E --method zero_shot_rules --provider openai --model <model>
stormlens run --event $E --method verified --provider openai --model <model>
stormlens run --event $E --method zero_shot_masked --provider openai --model <model>
stormlens evaluate --event $E --mlflow
stormlens dossier --event $E --method "verified:openai:<model>"
stormlens screen-eval --event $E --outcomes facility_outcomes.csv
stormlens dashboard --event $E
```

`--base-url` points the `openai` provider at any OpenAI-compatible server (OpenRouter, vLLM, Ollama).
API keys come from `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or `MODEL_API_KEY`.

**Facility data.** EPA's summary workbook gives each facility's coordinates, NAICS code and reporting
subparts; the parent-company file gives owners and ownership shares by year. Owner names are resolved to
SEC filers with `data/reference/entity_overrides.yaml` first, then exact and fuzzy matching; private and
foreign-listed owners are listed with a reason.

**Gas-supply data.** See `data/templates/README.md`. Links must predate the event; company statements about
force majeure are outcomes and belong in the gold labels, not the screen.

## Design

```
event config ─► facilities (GHGRP) ─► owner → SEC filer ─► hazard (GHCN stations) ─► gas links/notices/prices
                                                                     │
                                                         ranked screen + control issuers
                                                                     │
EDGAR filings ─► section-aware paragraphs ─► proxy strata ─► balanced sample ─► Label Studio (2 annotators)
                                                                     │                    │
                                               methods: keyword · zero_shot · +rules · +critic        frozen gold
                                                                     │                    │
                                                    grounding (exact offsets) ─► error taxonomy & metrics
                                                                     │
                                         Level-2 dossier (as-of, de-duplicated) · screen vs reported impact
                                                                     │
                                                         DuckDB · MLflow · Dash dashboard
```

* **One source of truth.** `schema.py` (Pydantic) defines gold labels, model output, the strict JSON schema
  sent to models, and validation. `codebook.py` renders both the human codebook and the model prompt.
* **Claims, not slots.** Any number of claims per passage, each with economic cause and booked line,
  scope, direction, certainty, attribution, value/unit, facility, metric, period, and an exact character
  span. Relations: `offsets`, `explains`. Look-alike spans (market prices, forecasts, other periods,
  boilerplate) are annotated so misleading extractions can be scored.
* **Structured output.** OpenAI-compatible `json_schema` (strict) or Anthropic forced tool use. No
  parsing workarounds. Cached by request hash.
* **Scoring.** Hungarian matching of claims; critical / major / minor errors; cluster bootstrap over issuers.

## Repository

```
src/stormlens/    schema, codebook, text, edgar, sections, candidates, sampling, labelstudio, llm, predict,
                  evaluate, dossier, agreement, store, tracking, dashboard, demo, cli, exposure/
configs/events/   uri_2021 (development), beryl_2024 (locked holdout), demo_fictional
data/reference/   EPA facility table, entity overrides, verified reference facts (CF Industries, LSB Industries)
data/uri_2021/    the Uri development dataset (see its README)
data/templates/   gas-supply and facility-outcome templates
docs/             PROTOCOL, CODEBOOK (generated), LABELLING_GUIDE
labelstudio/      config.xml (generated)
tests/            38 offline tests
```

## Credits

Designed by Anjali Khantaal; implemented with AI coding assistance (see CREDITS.md).
SEC filings are public records; NOAA and EPA data are US government works.
