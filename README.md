# WellPilot

**An AI agent that explains why a well's production changed, with every number traced to its source.**

WellPilot reads a field's daily production data, well-work reports, production logs and development plan, runs real analysis on them (decline fits, event detection, forecasts) and answers in plain words. A deterministic checker sends the answer back until every number, date and quote is found in the tool result it cites. It is built and tested on Equinor's open Volve field data (Norwegian North Sea, 2008-2016).

- **Live demo:** https://wellpilot.fly.dev. The recorded answers replay step by step with their checks and sources, and every data tab works; no API key needed. New questions are off there, since it runs without a model key.
- **Or run it locally:** [with no API key](#running-locally), or [with a key](#hosting-with-live-questions) to ask your own questions.

![Given data only up to the end of 2010, the agent found where F-12's decline changed, fitted from there, and forecast 2011 within 6%](frontend/public/og.png)

**At a glance**

- One question: about a minute and about $0.43 of model time, against an estimated 7-13 hours by hand (our estimate, not a timing).
- Forecast backtest: median error 13.8% vs 27.6% for the textbook whole-history fit (25 forecasts, 3 wells; a check, not a benchmark).
- Every number in an answer links to the tool result that produced it.

## The problem

When a well's output changes, a production engineer has to work out why (the reservoir running out, water breaking through, a dead sensor, work done on the well) and what the well will make next. The evidence is spread across a production database, PDF reports, daily drilling reports, production logs and spreadsheets, and every figure is pulled together and checked by hand, so one question takes one to two working days (our estimate, set against what operators have published; no one has timed it yet). Engineers spend up to 30% of their time searching for data and about as much again getting it into shape ([IPTC 12035](https://www.earthdoc.org/content/papers/10.3997/2214-4609-pdb.148.iptc12035)); more sources and their caveats are in [docs/impact-evidence.md](docs/impact-evidence.md).

## What WellPilot does

You ask a question in plain language. The agent plans, calls deterministic analysis tools over the field's data and reports, and returns a short answer in which every number opens the result it came from.

**Example** (a recorded run, with the data cut at 2010-12-31 so the agent sees nothing later):

> Which wells need attention right now, and why? Forecast the next 12 months of oil for the well that needs it most.

What comes back:

- **F-12 needs attention most.** Its oil rate averaged 55% less after 2010-05-02 than before. The choke was cut from 83% to 58% at the same time, so part of that drop was an operating decision, not the reservoir.
- **Its downhole pressure gauge has read nothing since 2010-10-12**, while the well kept flowing (about 123,000 m³ of oil since): a monitoring gap, not a pressure collapse.
- **Its water cut is about 69%**, past 50% since 2010-06-04.
- **Forecast for 2011: about 359,000 m³ of oil**, with a range of 324,000-470,000 built from the errors of earlier forecasts made the same way. It is marked as an inference, and the answer says the fit is poor.
- **F-14 also needs watching:** oil 34% lower on average after 2010-01-10, water cut 61%.

"Show what happened next" then reveals the hidden years. F-12 made 340,000 m³ in 2011: +6%, inside the range, though partly by luck (the rate per producing day was 12% low and the time on stream 20% high, and the two cancelled). Fits on fixed windows made the same day said +2% to +24%; the textbook fit on the whole history said 685,000 (+102%). The run took 12 steps and 23 tool calls, about a minute and about $0.43 of model time; the checker sent its first answer back with 6 problems, and the agent fixed them.

**Other recorded questions:**

- "Why did well F-12 decline faster after 2010? Compare with the 2005 development plan."
- "F-12's water cut is near 0.97 and its oil rate has fallen below 200 Sm3/d. What would you recommend doing to the well, and why?" (as of 2014-10-31). The agent found that a 2010 plug already shuts off everything below it, named the only gap left (3,147-3,161 m), warned that on the 2010 log a plug there would cut about 81% of the oil as well as 98% of the water, and asked for a new log before any job. Three weeks later the operator set its plug in that gap and also opened a new zone above it, which the agent had not proposed: water fell from 0.97 to 0.34 and oil rose from 177 to 857 Sm³/d, a gain that faded within months. We knew this job while building the agent, so this is a demonstration, not a blind test: [the full account](docs/2014-decision.md).
- "F-12's water cut fell from about 0.97 to about 0.3 at the end of 2014. What was done to the well, and why did the plug set in 2010 not do the same?"
- "What oil plateau rate and duration does the forecast figure on page 23 of the 2005 development plan show?" The agent reads the chart image, and a second model (SAM 3.1) measures the same pixels.
- "Over 2011 to 2013, how closely did F-12's monthly water cut follow its choke opening? Give the correlation and what it suggests." No tool computes this, so the agent writes and runs its own Python.

<details>
<summary>Terms used here</summary>

- **m³, Sm³/d:** oil and water in standard cubic metres (1 m³ is about 6.3 barrels), per day.
- **Water cut:** the share of water in the liquid a well produces; 0.80 means four parts water to one of oil.
- **Choke:** the valve that sets how much a well is allowed to flow.
- **Decline curve (Arps):** the textbook curve engineers fit to a well's falling rate to forecast it.
- **Production log (PLT):** a tool run down a flowing well that measures where along it the oil and the water come in.
- **Range (P90 to P10):** the low and high ends a forecast expects the outcome between.

</details>

## Why you can trust it

Engineers check AI output by hand: in a 2026 survey of over 400 engineering professionals and students, 86% used AI and 6% trusted its results without hesitation ([Omni Calculator](https://allwork.space/2026/02/86-of-u-s-engineers-use-ai-but-only-6-fully-trust-it-2026-survey-finds/)). Each answer comes with the means to check it:

- **A deterministic checker.** Every number, date and quote must be found in the tool result it cites, for the right well, quantity and direction; a cause or a forecast must be labelled an inference. It does not judge the reasoning, and some false statements still get through ([measured here](docs/testing.md)).
- **Clickable sources.** Any number opens the tool result it came from with the value marked, next to the hashed Python that computed it; any quote opens the report page with the passage outlined.
- **As-of mode.** Ask as of a past date and the tools return nothing after it (tested), then compare the answer with what the well actually did. Asked from memory with no data, the model guessed every question about F-12 wrong.
- **Field screen.** A rules-based screen, no model involved, ranks every well on any date by dead gauges, high water cut, steep decline, long shut-ins and steps down in rate. It is the Field tab, and the agent can call it.
- **Try to fool it.** Edit any finding of a finished answer (a number, a unit, a date, a well, a quote, a cause) and the checker runs again on the run's saved results, with no model involved.

## Results

**Forecast accuracy.** A rolling backtest: for each producer, every 6 months, the data is cut at that day and the next 12 months of oil are forecast, then compared with what the well produced. 25 forecasts in total (wells F-12, F-14, F-11).

| Method | Median error | Mean error | Off by more than 50% |
|---|---|---|---|
| WellPilot agent, its own fit window | 13.8% | 19.9% | 2 |
| Decline fit, last 3 months (the best fixed window, known only in hindsight) | 14.4% | 24.7% | 4 |
| Decline fit, whole history (textbook default) | 27.6% | 39.5% | 8 |

Against the textbook fit the agent halves the median error and is closer in 17 of 25 cases. Against the best fixed window it is about even on the median (closer in 15 of 25), with a lower mean error and fewer large misses, while nobody could have picked that window in advance. These are 25 overlapping forecasts from three wells of one field: a check, not a benchmark, too few for a significance claim, and also the cases the method was developed on. The full table and the misses are under [How it works](#forecast-backtest-in-full).

**Answers.** On 15 test questions (Nov 1, 2026), 12 answers were verified by the checker and 9 passed every check of the eval. On ten questions the agent had not seen before, 7 were verified, and read against the data 3 of those 7 still held an error of meaning the checker cannot see: verified means sourced, not right ([run by run](docs/testing.md#the-agent)).

**Time per question.** What one answer covers, counted from the data ([by hand vs with the agent](docs/by-hand-vs-agent.md)):

| Question | By hand | Estimated by hand | With the agent |
|---|---|---|---|
| Which wells need attention at the end of 2010, and next year's oil for the worst one | 4,544 daily rows, the 28 days of well-work reports since first oil (F-12 and F-14), the design limits in a 53-page Norwegian plan, decline fits on several windows and a range from earlier forecasts' errors | 7-13 h | 23 tool calls in about a minute, about $0.43, its numbers checked |
| What was done to F-12 in 2014, and why the 2010 plug did not work | 165 daily drilling reports, a production log in 3 digital passes and a 2009 one that exists only as pictures in a PDF | 7-15 h | 10 tool calls in 37 s, about $0.24 |

The hours are our estimate per step, not a timing: we found no published time study for these tasks. Timing one engineer on the first question is the next measurement.

## Who it's for

- **Production engineers** reviewing wells: why output fell, whether it is the reservoir or a dead gauge, what the well will make next year, how it compares with the development plan, and where a water shut-off would go.
- **Reserves and surveillance reviewers**, who have to show where every figure came from. Every number here links to the tool result and the hashed code that produced it, so the audit trail comes with the answer.
- **Operators and service companies** that run these reviews across many wells. Published workloads set the scale: a routine review at 5-15 minutes per well per day with 50-100 wells per engineer (Arrow Energy, SPE workshop 2025), and a review for intervention candidates at 3 days per well (SLB with Pertamina, 2024). The model has open weights, so it can run on the operator's own hardware next to its data.

Where it sits: decline-curve and surveillance software (OFM, Aries, PHDWin, a Spotfire dashboard) fits curves and plots the data an engineer picks; the engineer still reads the well-work reports and logs, decides what explains a change, and writes it up with sources. That is the part WellPilot does, on top of the same daily production export.

A pilot on another field needs its daily production export mapped to these columns, a one-file field description (see [Running it on another field](#running-it-on-another-field)), its well-work reports if it has them, and an engineer who answers the same questions by hand for a week, so the times and the answers can be compared.

## How it works

```mermaid
flowchart LR
  Q[Question] --> A[Agent loop on Muse Spark Open]
  A -->|tool calls| T[Deterministic tools: DuckDB, scipy, ruptures]
  A -->|page image + question| V[look_at_page: Muse Spark Open vision]
  T --> E[(Evidence log: E1, E2... with code hash)]
  V --> E
  A -->|submit_findings| C{Claim checker}
  C -->|problems| A
  C -->|verified| U[Answer: every number links to its evidence]
  E --> U
```

### Architecture

- **Data:** Volve daily production (xlsx) is cleaned into Parquet: zeros in pressure and temperature columns become missing, 228 days absent from the sheet are restored as zero-production days, and every change is logged. Volve's daily drilling and well-work reports (819 of them for the seven producing wellbores) are parsed into jobs. The production logs come from their digital files and, for a 2009 survey that exists only as plots, from the pictures.
- **Reports:** the 2005 development plan (Norwegian, 53 pages) and F-11 B's final well report on its completion (English, 64 pages, 28 of them pictures: survey tables, a time-depth chart, a wellhead schematic) are rendered page by page to PNG plus text. At ingest Muse Spark Open reads every page image and extracts structured facts with verbatim quotes; a deterministic review then checks each page the way the agent's answers are checked (quotes not on the page word for word, numbers no fact covers, a page of text with no facts) and sends the problems back until the model fixes them. Result: 512 facts, 507 quotes verbatim on the page, none unverified; each quote is located on the page image. Pages that are pictures are marked at render time, and the agent can read them itself with `look_at_page`.
- **Tools** (`backend/src/wellpilot/agent/tools.py`, `vision.py`): `list_wells`, `production_monthly`, `detect_events`, `fit_decline`, `forecast_production`, `waterflood`, `field_screen`, `run_sql` (one read-only SELECT, sandboxed), `calculate`, `search_reports`, `read_report_page`, `plan_vs_actual`, `field_vs_design`, `well_operations`, `production_log`, `look_at_page`, and `run_python` when a Modal sandbox is configured. Each successful call becomes evidence with its arguments, result, warnings and a hash of the tool's source and of the analysis modules it calls.
- **Agent loop:** the agent plans, calls tools (in parallel when it can), and submits findings, each with the numbers it writes declared as `{text, value, evidence_id}`. The checker's problems go back to it until the answer passes or the run reaches its limits; the UI shows each round and what changed. After an accepted answer, the same model reads it as a senior reservoir engineer and questions the reasoning (a second opinion); the agent gets one chance to settle the points, and if its revision does not pass the checker, the checked answer stands.
- **Checker** (`backend/src/wellpilot/agent/checker.py`): numbers are declared by the model rather than parsed from prose; English and Norwegian number formats, unit scales and dates written in words are handled. A number found in its evidence must not be held there only for another well, as another quantity, or with the opposite sign; a number the text ties to a date must stand in that date's row or event; a "from X to Y" must run the way the evidence's change does; a quote must be in its source word for word; a finding that states a cause, or rests on a poor fit or a forecast, must be marked an inference. It is tested in CI with property-based fuzzing, a corpus of 488 real submissions, metamorphic rewordings and model-written attacks. What gets past it depends on who writes the lie: the model attacking its own checker got 17 of 90 false versions through, and hand-written attacks aimed at likely holes got up to 47% through. Meaning in words is not checked: "most" for "least", "deeper" for "shallower", or a sound number in a wrong argument would pass. [Every figure, attack by attack](docs/testing.md).
- **Quality gates:** `python -m wellpilot.ingest.facts_gate` (free) checks the report facts; `python -m wellpilot.eval` runs 15 real questions through the agent and checks each answer: verified, the right tools, the facts a correct answer holds, what it must not say, a step and cost budget.

### Models

- **Muse Spark Open** (Meta's open-weight model, `meta-models/muse-spark-open-1026` on Baseten) is the agent: tool calling with parallel calls, structured submissions, and its visible reasoning streamed to the UI per step. It also reads the reports at ingest, reads report page images during a run (`look_at_page`), gives the second opinion on each accepted answer, transcribes a spoken question (`/api/transcribe`), and attacks its own checker (`agent/redteam.py`). Muse Spark on the Meta Model API is a drop-in alternative: the same OpenAI-compatible client serves both providers and `LLM_PROVIDER` switches them. Fireworks can serve the same model as a fallback.
- **SAM 3.1** (Meta's segmentation model, Meta Model API) reads pictures that hold numbers no file has: the plan's forecast curve off its Figure 4.2 (`ingest/figure.py`), and F-12's production logs off their plots (`ingest/log_plots.py`): the 2009 survey, which exists only as pictures, and the 2010 one, whose digital files check the method (median gap about 1% of the flow at each depth). Each is a segmentation call with a few words ("magenta line", "green area", "cyan area", "black area"), its mask decoded with Meta's `meta-sam-parser`, the axes calibrated from marks found in the image, and a colour trace of the same pixels as a check. Where colour alone cannot follow a curve, SAM is the only reading: on F-11 B's time-against-depth chart (`ingest/figure_bw.py`) the operations curve is black among black labels, and a trace of dark pixels leaves the curve for the labels in 10% of the columns, while SAM's mask follows it ([overlay](docs/evidence/figure-bw-overlay.png): orange the dark-pixel trace, blue SAM).
- **Two models on one picture.** When the agent reads the plan's forecast chart, each figure reading that can be compared (a rate at a date, the plateau's rate or length) is set against SAM's measurement of the same pixels, within a quarter of a gridline fixed in advance (250 Sm³/d on a rate, 3 months on a length). The agent sees only whether SAM agrees and by how much, so it cannot swap its reading for SAM's; while any reading disagrees, the page's readings stay inferences, and the checker sends back a disputed value written as the figure's. The model reads the plateau rate within a gridline of SAM (8,400 against 8,464 Sm³/d) but keeps reading its length as about 2 years, against SAM's 19 months, which is what the plan's text says.
- **Modal** runs the agent's own Python when no tool fits (`agent/sandbox.py`): no network, a time and memory limit, and the field's tables cut at the question's date. The code and what it returned are evidence like any tool's; numbers typed into the code are not evidence, code that reads no data is refused, and whatever code returns stays an inference. At most four calls per question.
- **Why open weights matter here:** production data and well reports are an operator's most guarded data. An open-weight model can run on the operator's own hardware with this same code.

### Stack

- **Backend:** Python 3.13, FastAPI, Server-Sent Events, DuckDB, pandas, scipy, ruptures, pypdfium2, the `openai` client. Runs are background tasks saved as JSON and replayable. About 2,600 tests, including the recorded runs replayed in CI.
- **Frontend:** React, TypeScript, Vite, uPlot, hand-written SVG charts. A control-room palette after ISA-101: grey by default, colour only for meaning (oil green, water blue, amber caution, red alarm). "Verified" is a check mark and words, never green, since green means oil. One more colour, a dark blue-green, marks only what you can act on and where you are (the step, the tab, buttons, links).
- **Agent SQL** is checked before it runs and runs in its own process, capped at 768 MB of memory (DuckDB's own limit does not bound lists built in one call).

### Data: Volve

Contains data from the Volve field dataset, made available by Equinor and the former Volve license partners (ExxonMobil Exploration & Production Norway AS, Bayerngas Norge AS) under the [Equinor Open Data Licence](https://www.equinor.com/content/dam/statoil/documents/what-we-do/Equinor-HRS-Terms-and-conditions-for-licence-to-data-Volve.pdf). The data is provided "as is". The data stays under that licence, not under this repository's code license. This project is not affiliated with or endorsed by Equinor or the Volve license partners.

Dataset page: https://www.equinor.com/energy/volve-data-sharing

A caution on reading it: Volve's daily volumes per well are allocated from the platform's metered totals, so one well's oil and water, and what is built on them (water cut, WOR, the comparison with production logs), carry that allocation's error.

### What it found in the Volve data

From the recorded runs and the data tabs (all reproducible with the tools in this repo):

- **A dead gauge, not a collapsing reservoir.** F-12's downhole pressure reads 0 from 2010-10-12 to the end of the data: 2095 zero readings, while the well went on to make 1,133,053 Sm³ of oil. A naive reading is a pressure collapse; the agent rules it out.
- **Water broke through when the plan said, though sooner by volume.** The 2005 plan expects injection water to break through "etter omlag 2 år" (after about 2 years), with about 6 MSm³ produced by then. F-12's water cut passed 5% on 2009-10-31, 20.6 months after first oil, but with the field at about 4.0 MSm³ (F-14 at 3.1 MSm³, in June 2009), and its oil rate moved from a plateau of 4,050 Sm³/d on average to 1,146 after 2010-07-18: a gradual shift as water took over (about 22% across the change itself), not a step.
- **The May 2010 change was a choke-back.** F-12's oil rate averaged 55% less after May 2010 than before (21% across the change itself): after four days fully open, the choke was cut over the last week of April to about 60% (from about 83% to 58% in the four weeks either side) while the water cut stayed near 0.46 and the downhole pressure rose.
- **Where F-12's water came from, from a log that was only a picture.** In March 2009, a year after first oil, a production log found oil coming from all five perforated zones, 10-17% of it from below 3200 m, and no water. That survey survives only as plots in its interpretation report; read off them by SAM 3.1, the upper two zones gave 83% of the oil at the high rate (0.829), where the report says "~83% of oil produced from the upper 2 completions". The September 2010 log (digital files) found the oil only between 3132 and 3165 m and the water below it, about a third of it below 3210 m. The bridge plug set at 3210 m the next day left the water cut where it was (0.64 to 0.68 over the 60 days either side). The plug of November 2014 at 3150 m, below 97-100% of the 2010 water (and 73-81% of its oil), with a new zone opened just above the top one, took the water cut from 0.97 to 0.34 and oil from 177 to 857 Sm³/d. The gain shrank but lasted: the monthly water cut was back to 0.50 by March 2015 and 0.80 by January 2016, and monthly oil fell to 386 Sm³/d by October 2015, still twice the 177 before the job.
- **The field reached its design water cut when the plan expected it to close.** The plan's facility limit is "Maksimum vannkutt 0,80". The field as a whole reached 0.80 in June 2012 and was at or above it in 27 months up to 2016. Liquid and water handling never ran over, by month or by day: liquid peaked at 11,438 Sm³/d as a monthly average (12,756 on its highest day) against 13,000, and water at 10,240 Sm³/d on its worst day against the 10,400 the platform could handle (13,000 x 0.80). Oil and injection went over on single days: oil above its 9,000 Sm³/d capacity on 49 days in 2008-2009 (up to 9,437), though no month averaged over it; injection at or above its 16,000 Sm³/d capacity on 231 days, and as a monthly average in 3 months (up to 17,206 Sm³/d in December 2008).
- **Water, not pressure.** From 2010 to 2014 F-12's liquid rate held near 5,000 Sm³/d while its choke opened from about 53% to 100% and water cut rose from 0.57 to 0.96: consistent with water taking the well's capacity rather than the reservoir losing pressure. Injection replaced what was produced at reservoir conditions (a ratio of 1.0-1.1 every year with the plan's oil formation volume factor, 1.385), so pressure support held. With data to the end of 2012, the WOR trend left 165k Sm³ before a 0.90 water cut and 560k before 0.95. That overstated it: the well reached a 0.95 water cut in April 2014 after about 162k, and more than half of the 444k it made from 2013 on (248k) came after the November 2014 water shut-off, which no trend could see.
- **The plan's figure says what its text means.** Read off Figure 4.2 by SAM 3.1, the plan's drawn plateau is 8,464 Sm³/d for 19 months; its text says "Platåraten på 9.000 Sm3/d vil vare om lag 19 måneder" (the plateau of 9,000 Sm³/d will last about 19 months) and that a regularity of 94% underlies its profiles: 9,000 x 0.94 = 8,460. The field itself peaked at 8,924 Sm³/d per calendar day in its best month.
- **A report only a picture can answer.** F-11 B's completion report (filed under F-12 in the Volve data) keeps its survey tables and the completion's time-depth chart as images: the chart ends the job on 23.07.2013, and the production data shows F-11's first oil the next day.
- **The field outlived its plan.** The plan's P50 forecast was 11.34 million Sm³ by 2012. The field produced 10.04 million Sm³ by 2016, 2.48 million of it after the plan's last year: 1.52 million from wells drilled later (F-11, F-15 D, F-1 C) and an injector turned producer (F-5), 0.96 million from F-12 and F-14. The plan assumed first oil in March 2007 and the field started in February 2008, so year by year from each start: ahead in the first year (1.76 against 1.53 million Sm³), behind from the second.

### Could the model just remember Volve?

Volve is a public dataset, and a model may have read about it. Three things keep the as-of answers honest:

- **The tools never return data after the chosen date** (tested), and a question asked as of a past date does not name the field or its operator in the prompt (since Oct 28, 2026; the 25 backtest runs are older, see below). Well names and the 2005 plan would still identify it to a model that knows Volve well.
- **We asked the model what it remembers**, with no tools and no data (`python -m wellpilot.memory_probe`, Muse Spark Open, Oct 28, 2026; answers in [docs/evidence](docs/evidence)). Allowed to say it did not know, it declined every question about F-12. Made to guess (`--guess`), it got each one wrong, one in the wrong direction; only the field's end, widely published, it knew:

  | Question | The model's guess, from memory | The data |
  |---|---|---|
  | F-12's oil in 2011 | about 210,000 m³ | 340,000 m³ (the agent's forecast from the data: 359,000) |
  | F-12's downhole gauge in 2010 | drifted, failed around June | read zero from 2010-10-12 on |
  | Work on F-12 in November 2014, and after | a scale clean-out; a lower rate after | a plug at 3150 m and a new zone opened; oil from 180 to 860 m³/d |
  | F-12 at the end of 2012 | about 350 m³/d of oil, water cut 0.70 | about 600 m³/d, water cut 0.88 |
  | When the field stopped, and its total | September 2016, about 10 million m³ | September 2016, 10.0 million m³ |

- **A field no model can have read about.** `python -m wellpilot.synthetic` generates six wells with known causes planted in them (a dead gauge, a choke cut, depletion, an injector stopping), run through the same ingest, tools and agent (see [Running it on another field](#running-it-on-another-field)).

### Forecast backtest in full

| Method | Median error | Mean error | Off by more than 50% |
|---|---|---|---|
| WellPilot agent on Muse Spark Open, its own fit window | 13.8% | 19.9% | 2 |
| Decline fit, last 3 months (best fixed window, known only in hindsight) | 14.4% | 24.7% | 4 |
| Decline fit, last 24 months | 15.4% | 27.3% | 6 |
| Decline fit, last 6 months | 19.7% | 31.6% | 5 |
| Decline fit, last 12 months | 20.6% | 28.1% | 6 |
| Decline fit, whole history (textbook default) | 27.6% | 39.5% | 8 |
| Rule, no model: fit after the last change point or well job | 21.2% | 28.7% | 5 |

The agent's large misses are all F-12: from 2013-08 (+69%), for a year that ended before the 2014 workover, when every method was 56-106% high because the well's decline steepened as its water cut passed 0.95; from 2014-02 and 2014-08 (-42%, -74%), across the restart after that workover, which no method saw coming; and from 2010-08 (-48%, where the last 12 months gave -19%).

The last row is the agent's own method written as a rule, with no model: fit from the later of the last detected change point and the last well-work job. The agent beats it on the median (14% against 21%) and on large misses (2 against 5), but is closer in only 12 of 25 cases: case by case they are even, and the model's reading of each well pays off where the rule picks a bad window.

Each case scores the forecast the agent's answer cites. Agents often try several windows and answer with one; in 10 of the 25 runs that is not their last forecast call. Scoring the last call instead gives a median of 14.3% and three large misses.

Uncertainty: a range from the fit's scatter (bootstrap) held the actual volume in 40% of the agent's forecasts. Each forecast also reports a range built from the errors of forecasts made the same way from earlier dates; it held the actual in 76% (13 of 17 forecasts with enough history). What such a range can promise depends on how many past forecasts it is built from: an 80% range from 5 past errors, as most of these have, covers about 67% (the forecast says so). The same kind of range on the last-3-months fit held in 89% of its 19 forecasts. Each forecast also gives the P50 of every Arps model, since the choice of model can matter as much as the data.

Arps fits keep b at most 1 (harmonic): a waterflooded conventional well in boundary-dominated flow does not decline with b above 1, and letting b run to 2 made short windows overstate the tail. All 25 agent runs were made on Oct 27, 2026 with Muse Spark Open on Baseten, with the prompt of that day, which still named Volve and carried examples drawn from F-12 (23 verified by the checker; 2.4M input and 0.19M output tokens, about $3.80 in total); the table refits each with the window and model the agent chose.

### More to see in the app

- **Watch the forecasts in order.** On the Forecasts tab, under Past forecasts, a slider runs through every forecast made for F-12 (12 of them, 2009-2015) on fixed axes: the agent's window and forecast, the textbook fit's, and what the well then produced, with a running median error for both. It shows the December 2014 restart that no method saw.
- **Inside the well.** The Inside the well tab puts F-12 along its depth: its two production logs (March 2009 and September 2010) as the share of oil and water coming from below each depth, the five perforated zones, the plugs set in 2010 at 3210 m and in 2014 at 3150 m, and what the well produced in the 60 days before and after each job.
- **Field history.** The History tab replays the field screen at every month end with the well work on one axis.
- **Drag to ask.** Drag across a span on the well chart; a chip offers "Ask what happened to F-12 between ... and ...", which fills the ask bar with the dates.
- **Let the model try to fool the checker.** "Let the model try", next to "Check this version", asks Muse Spark Open to write false versions of a finding that read as naturally; each goes through the same checker, and the panel shows each attempt as a word diff and whether it was caught. `python -m wellpilot.agent.redteam` does it for whole runs.
- **Ask by voice.** The microphone button records up to 15 seconds; the same open-weight model transcribes it and the question lands in the ask bar for you to check before sending.

### Running it on another field

The analysis tools, the agent loop, the checker and the UI work on any daily production table with the same columns (date, well, hours on stream, oil, water, gas, water injected, downhole and wellhead pressure, choke). What is specific to Volve:

- the ingest's column map and cleaning rules (`backend/src/wellpilot/ingest/production.py`): another source needs its own map, and its own quirks (units, monthly data, how missing values are written);
- the report registry (`backend/src/wellpilot/ingest/reports.py`) and the two plan tools, which parse this plan's production table and design limits (`plan_vs_actual`, `field_vs_design` in `agent/tools.py`), and the plan's oil formation volume factor used for voidage (`analysis/waterflood.py`);
- a `field.json` describing the field for the system prompt (Volve's description is the default).

**Tested on a synthetic field.** `python -m wellpilot.synthetic` writes six wells (2015-2020) with planted events through the same ingest, and records what was planted; `DATA_DIR=data/synthetic` points the app, the agent and the eval at it. On five questions the agent found the planted causes: a dead downhole gauge on its day, a step down that was a choke cut (operations, not the reservoir), a well depleting with no water (pressure 280 to 150 bar), and a faster decline after an injector stopped (the latest run says injection support fell, without naming the injector). Its 12-month forecast from after the choke cut came within 5% of the outcome (the whole-history fit: +25%). It also showed a weakness, now fixed: the regime-change detector found steps in smooth declines and overstated real steps (-65% for a planted -40%), and the agent repeated those as facts, which the checker cannot catch because they are in the evidence. A change point now has to leave the smooth Arps curve around it, and each one reports the change across it (4 weeks each side, -41% for the planted -40%) next to the change between the periods. Rerun on the fixed detector, the agent called P-3 and P-4 healthy, with stable declines, measured the choke cut as 41% across the change, and forecast P-2 within 5% again (its band from past errors held).

## Running locally

### With no API key

The recorded answers replay step by step with their checks, reveals and evidence, every data view works, and only a new question is refused until a key is set. Both ways below were tested from a fresh clone with no keys.

With Docker (about a minute to build), then open http://localhost:8080:

```bash
git clone https://github.com/EmilJaf/wellpilot && cd wellpilot
scripts/fetch_data.sh
docker build -t wellpilot .
docker run --rm -p 8080:8080 wellpilot
```

Without Docker (needs Python 3.13, [uv](https://docs.astral.sh/uv/), Node.js and pnpm), from the repository root:

```bash
git clone https://github.com/EmilJaf/wellpilot && cd wellpilot
scripts/fetch_data.sh
mkdir -p data/runs && cp backend/tests/fixtures/runs/*.json data/runs/
cd backend && uv sync && uv run uvicorn wellpilot.main:app
```

The first start takes up to a minute; wait for "Application startup complete". Then, in a second terminal from the repository root, run this and open http://localhost:5173:

```bash
cd frontend && pnpm install && pnpm dev
```

`scripts/smoke_image.sh wellpilot` checks such an image the way CI does (health, the page, the recorded runs replay, a new question refused without a key, a clean stop).

### Development

```bash
cp .env.example .env                   # fill in the API keys
git config core.hooksPath .githooks    # scan for secrets before each commit (needs gitleaks)

cd backend
uv sync
uv run uvicorn wellpilot.main:app --reload   # API on :8000

# in a second terminal, from the repository root
cd frontend
pnpm install
pnpm dev                                     # UI on :5173, proxies /api to :8000
```

Tests and lint:

```bash
cd backend && uv run pytest && uv run ruff check .   # fast tests; add -m "slow or not slow" -n auto for all, as CI does
cd frontend && pnpm lint && pnpm build
```

### Data

`scripts/fetch_data.sh` downloads the processed data the recorded answers were made with (a release asset of this repository, 46 MB, checked against the sha256 pinned in `deploy/data.env`) into `data/processed`. To build it yourself instead, download these files from the Volve dataset:

- `Production_data/Volve production data.xlsx` into `data/raw/production/`;
- `Reports/Volve PUD .pdf` into `data/raw/reports/Volve_PUD.pdf`;
- `Well_logs/14.DIV. REPORTS/15_9-F-12/COMPLETION_REPORT_3.PDF` (F-11 B's completion report) into `data/raw/reports/F11B_Completion_FWR.pdf`.

Then build the processed data:

```bash
cd backend
uv run python -m wellpilot.ingest.production     # cleaned production Parquet
uv run python -m wellpilot.ingest.reports        # report pages as PNG + text
uv run python -m wellpilot.ingest.report_facts   # facts read by Muse Spark (calls the LLM; the plan by default)
uv run python -m wellpilot.ingest.operations     # well work, from the daily reports
uv run python -m wellpilot.ingest.log_plots      # the logs' plots, read by SAM 3.1 (calls it; saved answers are reused)
uv run python -m wellpilot.ingest.production_logs
uv run python -m wellpilot.ingest.figure         # the plan's curve, read by SAM 3.1 (calls it)
uv run python -m wellpilot.analysis.timeline     # the field history
uv run python -m wellpilot.backtest              # forecast accuracy
```

After an ingest change, `scripts/publish_data.sh` uploads `data/processed` as a new release asset and pins it in `deploy/data.env`; commit that file and push.

### Hosting with live questions

One Docker image: the API serves the built frontend and the processed data, so the app runs as one process on one machine (runs, the token budget and the rate limits live in its memory). CI builds the image on every push and runs `scripts/smoke_image.sh` on it (no API key, so no tokens). The live demo runs this image on Fly.io with no key (`fly.toml`; deploy with `scripts/fetch_data.sh && fly deploy`).

To take live questions, pass the model key and turn on the public limits:

```bash
docker run -p 8080:8080 \
  -e BASETEN_API_KEY=... \
  -e OPERATOR_KEY=$(openssl rand -hex 24) \
  -e FIREWORKS_API_KEY=... \
  -e MODAL_TOKEN_ID=... -e MODAL_TOKEN_SECRET=... \
  wellpilot
```

`OPERATOR_KEY` lifts the limits for you: in the browser console, `localStorage.operatorKey = '<the operator key>'`. `FIREWORKS_API_KEY` lets Muse Spark Open on Fireworks take over when Baseten's key or credits stop; the Modal token enables `run_python` in Modal Sandboxes. Both are optional.

The image sets `PUBLIC=true`, so it lists only `FEATURED_RUNS` (set in the `Dockerfile`; each must be frozen in `backend/tests/fixtures/runs`, a test checks). Public limits (settings in `backend/src/wellpilot/config.py`, each overridable by an environment variable): 3 runs at once, 6 runs per visitor per hour, 3M tokens per day (`DAILY_TOKEN_BUDGET`), 600 s per run, 14 steps per run.

## License

Code: [MIT](LICENSE). Volve data: the Equinor Open Data Licence, see [Data: Volve](#data-volve). The `meta-sam-parser` dependency is Meta's, under the SAM License; its text ships with the package (`meta_sam_parser-*.dist-info/licenses/LICENSE`) and so inside the Docker image.

## Origin

Started at the Meta Global AI Developer Hackathon 2026 (October 26 - November 4).

Hackathon demo video: https://youtu.be/sfALFx8DpYM
