# Practice answer key (6 passages in `tasks_practice.json`)

Label all six yourself first, then compare. These passages are outside the sample and are never scored,
so reading this key does not affect the study. Where your answer differs, re-read the rule given.

---

**P1 · CF 10-K, filed 2021-02-24.** "...The average daily market price at the Henry Hub was $1.99 per MMBtu
for 2020 compared to $2.51 per MMBtu for 2019..."

* Passage label: **context**
* Highlight with **market_price**: "The average daily market price at the Henry Hub was $1.99 per MMBtu for
  2020 compared to $2.51 per MMBtu for 2019"
* No claims. Why: these are market benchmark prices, and for 2020, before the storm (codebook: market prices
  alone are context).

---

**P2 · CF 10-Q, filed 2021-05-06.** "In addition to the impact of market conditions, winter storms and
manufacturing and maintenance activity discussed above, ... we reported net earnings ... of $151 million"

* Passage label: **context**
* No claims, nothing to highlight.
* Why: it mentions winter storms but does not say *what* the storm did here (that is "discussed above", in
  other passages). The $151 million is total quarterly earnings, not the storm's effect. Recording it as a
  storm effect would be exactly the misleading error the project measures.

---

**P3 · CF 10-Q, filed 2021-08-09.** The Winter Storm Uri paragraph ending "...we recognized a gain of $112
million, which is reflected in cost of sales ... for the six months ended June 30, 2021."

* Passage label: **impact**
* Claim 1, highlight "these plants either operated at reduced rates or temporarily suspended operations":
  cause `operations` · booked_line `not_financial` · scope `component` · direction `loss` · certainty
  `actual` · attribution `named_event` · period_type `event` · value and unit empty · facility empty
  ("certain of our manufacturing locations" names none) · metric "plant operating rates"
* Claim 2, highlight "we recognized a gain of $112 million, which is reflected in cost of sales": cause
  `gas_contract` (the economic source, even though it is booked in cost of sales) · booked_line
  `cost_of_sales` · scope `component` · direction `gain` · certainty `actual` · attribution `named_event` ·
  period_type `year_to_date` (six months) · value `112` · unit `USDm` · metric "gain on net settlement of
  gas contracts"
* No relation: the passage does not say the gain offset the lost production.

---

**P4 · CF 10-Q footnote, filed 2021-08-09.** "...For the six months ended June 30, 2021, excludes the $112
million gain on net settlement of certain natural gas contracts with our suppliers due to Winter Storm Uri"

* Passage label: **impact** (it attributes a realized effect to the storm, even inside a footnote)
* Claim, highlight "the $112 million gain on net settlement of certain natural gas contracts with our
  suppliers due to Winter Storm Uri": cause `gas_contract` · booked_line `not_stated` · scope `component` ·
  direction `gain` · certainty `actual` · attribution `named_event` · period_type `year_to_date` · value
  `112` · unit `USDm`
* Why: rule 5, repeats are labelled again; the dossier step removes the duplicate later. This is a hard
  case. If you chose `context`, decide now which reading you will use for every similar footnote.

---

**P5 · Mosaic 10-Q, filed 2021-08-03.** Brazil segment sales "...favorably impacted by approximately $250
million due to higher finished goods sales prices, partially offset by ... lower finished goods sales
volumes of approximately $50 million..."

* Passage label: **context**
* Highlight with **unrelated_offset**: "partially offset by the impact of lower finished goods sales volumes
  of approximately $50 million"
* Why: nothing here is about the storm. The "partially offset" wording is exactly what a careless model
  might turn into a storm offset.

---

**P6 · Mosaic 10-Q risk factor, filed 2021-11-02.** Brine inflows at the Esterhazy potash mine.

* Passage label: **context**
* Nothing to highlight (optional: `generic_risk` over the whole passage).
* Why: unrelated to weather or the storm. Most of the sample's background passages are like this: decide in
  under 30 seconds and move on.
