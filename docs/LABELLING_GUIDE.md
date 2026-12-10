# Labelling guide (one person)

## What you are labelling, and why

The project asks: **when an AI reads company filings after a storm, how often does it give an investor a
wrong picture?** To measure that, we need the right answers for a set of passages, written by a person
before any AI sees them. Those right answers are your labels. Later, the AI reads the same passages and the
code counts where it disagrees with you, especially the serious mistakes (calling a gain a loss, calling
one part of the effect the company's overall result, treating a market price as the company's cost).

Without your labels there is nothing to score the AI against. That is why labelling is the core of the
study, and why it has to be done carefully and before you look at any AI output.

**What one label is.** For each passage (one paragraph from a 2021 filing) you answer:

1. Does this paragraph say Winter Storm Uri actually affected this company? (the **passage label**)
2. If yes, what were the effects? For each one, you highlight the exact words and fill in a few fields:
   what caused it, gain or loss, how big, which plant.
3. Are there words that *look* like a storm effect but are not (a Henry Hub price, a forecast, another
   storm)? You highlight those too, so the scorer can catch an AI that falls for them.

## Why no second person is needed

A second annotator is the usual way to show labels are reliable, but one careful person is standard for a
pilot. Instead, you check your own consistency: after finishing all passages, you label **9 of them again**
(a "recheck"), at least a day later, in a different order, without looking at your first answers. The code
compares the two passes. High agreement shows your rules are clear and your labels are stable; low agreement
on a field shows which rule needs tightening. Later, the AI cross-check flags further disagreements for you
to review, and every change you accept is logged with a reason.

## The whole journey

| # | Step | Time |
|---|---|---|
| 1 | Install and set up Label Studio | 20 min |
| 2 | Practice on 6 passages, then compare with the answer key | 30 min |
| 3 | Label all 41 passages (first pass) | about 2–2.5 h |
| 4 | Export, import and freeze your labels | 10 min |
| 5 | Next day or later: relabel 9 passages (recheck) | about 20–30 min |
| 6 | Import the recheck and see your consistency | 5 min |
| 7 | Run the AI methods and score them | 30 min + model time |

---

## Step 1. Install and set up (once)

You need Python 3.10 or newer. Open Terminal and run, one line at a time:

```sh
cd ~/Downloads                      # or wherever you saved the zip (or: git clone <your repo URL>)
unzip stormlens_v3_uri.zip
cd storm-disclosures
python3 -m venv .venv
source .venv/bin/activate           # run this again every time you open a new Terminal window
pip install -e ".[dev,annotation]"  # installs stormlens and Label Studio
stormlens --help                    # check: prints a list of commands
label-studio start                  # opens http://localhost:8080 in your browser
```

The first `stormlens` command you run loads the dataset from `data/uri_2021/` automatically; nothing needs
downloading. Leave the Terminal window open while you label. In the browser:

1. **Sign up** with any email and password. The account exists only on your computer.
2. Click **Create Project**, name it `Uri practice`.
3. Open the **Labeling Setup** tab, click **Custom template** (left list), then **Code**. Delete everything in
   the box, open `labelstudio/config.xml` from the project folder in a text editor, copy all of it, paste it
   into the box, and click **Save**.
4. Open the **Data Import** tab, upload `data/uri_2021/tasks_practice.json`, click **Save**. You should see
   6 tasks.
5. Repeat 2–4 for a project `Uri first pass` with `data/uri_2021/tasks_primary.json` (41 tasks).
6. Repeat 2–4 for a project `Uri recheck` with `data/uri_2021/tasks_recheck.json` (9 tasks). **Do not open
   it until Step 5.**

## Step 2. Practice (6 passages)

1. Open `Uri practice` and click **Label All Tasks**.
2. Label all six using Steps 3a–3f below.
3. Then open `data/uri_2021/practice_answer_key.md` and compare. Where you differ, re-read the rule the key
   cites. If you disagree with a rule, change it now (in `src/stormlens/codebook.py`, then run
   `stormlens codebook` and paste the new `labelstudio/config.xml` into all three projects). Once Step 3
   starts, the rules stay fixed.

## Step 3. First pass: label all 41 passages

Open `Uri first pass` and click **Label All Tasks**. For every passage:

**3a. Read the header and the passage.** The header shows company, document, filing date and section.

**3b. Choose the passage label** (under the text):

| Label | Use when |
|---|---|
| `impact` | the passage says the storm actually affected this company: a loss, a gain, an outage, a recovery |
| `no_material_effect` | it explicitly says the storm had no material effect, or operations continued |
| `forecast` | it only gives expectations about the storm's effect |
| `context` | everything else. Most passages. Decide in under 30 seconds and submit |

**3c. For `impact` (or `forecast`), mark each separate effect as a Claim:**

1. Click the green **Claim** button above the text (or press `1`).
2. With the mouse, select the exact words that state the effect, including the number and what it
   measures, e.g. "recognized a $112 million gain on the net settlement of certain natural gas contracts".
3. Click the highlighted words. The fields appear below the text. Fill them in (table below).
4. Repeat for every other effect in the passage.

**3d. Highlight look-alike words** with the grey buttons (no fields needed):
`market_price` (a hub or benchmark price), `forecast` (an expectation inside a passage about what happened),
`other_period` (another storm or year), `generic_risk` (risk-warning boilerplate), `unrelated_offset`
("partially offset by" wording not about the storm).

**3e. Relations (only when they apply).** Click the first highlighted claim, click the relation icon in the
right-hand panel (two linked boxes), then click the second claim. Set the relation name:
* `offsets`: from the loss to the gain that reduced it, only if the passage links both to the storm and says
  one reduced the other.
* `explains`: from one effect to the company-wide net figure, when both are in the passage.

**3f. Click Submit.** Never skip a passage; `context` is a real answer.

### The fields for each Claim

| Field | What to choose |
|---|---|
| cause | What caused it economically: `operations` (downtime, lost output), `gas_contract` (gain or loss from settling or selling gas contracts, even if booked in cost of sales), `cost` (repairs, feedstock, replacement product), `sales`, `insurance`, `net_result` (only a stated company-wide total), `other` |
| booked_line | Where the filing says it was recorded (`cost_of_sales`, `revenue`, ...). `not_financial` for tons or days. `not_stated` if not said |
| scope | `component`, unless the passage states the storm's combined effect on the whole company: then `company_net` (and cause `net_result`) |
| direction | From the company's view: `loss`, `gain`, `mixed`, `unknown` |
| certainty | `actual`; `estimated` if "about", "approximately", "we estimate"; `expected` if forward-looking |
| attribution | `named_event` ("Winter Storm Uri"), `dated_event` ("the February 2021 cold weather"), `implied` |
| period_type | `event`, `quarter`, `year_to_date` (e.g. six or nine months), `annual`, `unknown` |
| value + unit | Type only the converted number: $112 million → `112` + `USDm`; $750,000 → `0.75` + `USDm`; 97 thousand tons → `97000` + `tons`; four days → `4` + `days`. Leave both empty if there is no single storm-only figure |
| facility | The plant name if the effect is tied to one plant (e.g. `El Dorado`), otherwise empty |
| metric | A short name for what is measured, e.g. `gain on net settlement of gas contracts` |

### Eight rules for hard cases

1. **One part is never the whole.** CF's $112 million gain is one component; its CEO said the storm's net
   effect was a loss. Use `company_net` only when the passage states the combined effect.
2. **A market price is not the company's cost.** "Henry Hub reached $23.61 per MMBtu" → `context`, with the
   price highlighted as `market_price`.
3. **Mixed causes get no value.** "Lower production due to Winter Storm Uri and maintenance" → a claim with
   value and unit empty.
4. **One claim per plant** when each plant is described separately; one claim for a combined total.
5. **Label repeats again.** The $112 million appearing in a later filing is labelled there too.
6. **Industry effects are not company effects.** "Lower fertilizer supply due to outages during Winter
   Storm Uri" → `context`, unless it means this company's own plants.
7. **Other storms are other periods.** Hurricane Ida (August 2021) is not Uri → `other_period`.
8. **Use only the passage**, even if you know more.

**Pace.** About 4 minutes for an impact passage and under a minute for `context`. Work in one-hour sessions;
Label Studio saves as you submit, and you can stop and continue any time (`label-studio start` again).

## Step 4. Export, import and freeze

1. In `Uri first pass`, click **Export** → **JSON** → **Export**. Move the downloaded file into the project
   folder and rename it `first_pass_export.json`.
2. In Terminal (inside `storm-disclosures`, with `source .venv/bin/activate` done):

```sh
E=configs/events/uri_2021.yaml
stormlens import-labels --event $E --export first_pass_export.json --as primary
stormlens freeze --event $E --who primary
```

`import-labels` checks every label against the rules and stops with a message naming the passage if
something is inconsistent (for example a value without a unit). Fix it in Label Studio, export again and
re-run. `freeze` locks your answers with a fingerprint; after this, changes can only be recorded as logged
adjudications. **Freeze before running any AI.**

## Step 5. Recheck (at least one day later)

Open `Uri recheck` and label its 9 passages from scratch, exactly as in Step 3. Don't look at your first
pass. They come in a different order on purpose. Then export it as `recheck_export.json`.

## Step 6. Your consistency

```sh
stormlens import-labels --event $E --export recheck_export.json --as recheck
stormlens agreement --event $E
```

You get: how often your passage labels matched (`label_agreement`, and `label_kappa`, which corrects for
chance), agreement per label, how often your claims matched (`claim_f1`), and offset agreement. As a rough
guide, kappa above 0.8 is very good and 0.6–0.8 is acceptable for a pilot. Report the numbers as they are.

## Step 7. Run the AI methods and score them

You need an API key from a model provider. Set it in Terminal (never paste it into a chat or a file you
share):

```sh
export OPENAI_API_KEY="..."        # or: export ANTHROPIC_API_KEY="..."
stormlens run --event $E --method keyword
stormlens run --event $E --method zero_shot       --provider openai --model <model-name>
stormlens run --event $E --method zero_shot_rules --provider openai --model <model-name>
stormlens run --event $E --method verified        --provider openai --model <model-name>
stormlens run --event $E --method zero_shot_masked --provider openai --model <model-name>
stormlens evaluate --event $E
stormlens dossier --event $E --method "verified:openai:<model-name>"
stormlens dashboard --event $E                     # open http://127.0.0.1:8050
```

For Anthropic models use `--provider anthropic`. Results are saved in `reports/` and shown in the dashboard.

**Optional, for the exposure question.** Open `data/uri_2021/facility_outcomes_draft.csv` and fill the
`affected` column (`yes`, `no` or `unknown`) for each plant from your frozen labels, then run
`stormlens screen-eval --event $E --outcomes data/uri_2021/facility_outcomes_draft.csv`.

## If something goes wrong

| Problem | Fix |
|---|---|
| `stormlens: command not found` | Run `source .venv/bin/activate` inside the project folder |
| Label Studio crashes at start with a "sentry" error | `pip install "sentry-sdk<3"` and start again |
| The fields don't appear after highlighting | Click the highlighted words once to select the region |
| `import-labels` reports a problem with a passage | Open that passage in Label Studio, fix it, re-export, re-import |
| `freeze` says labels must cover the sample | Some passages have no submitted label; finish them in Label Studio |
