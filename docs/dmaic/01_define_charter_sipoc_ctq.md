# DEFINE: Project Charter, SIPOC & VOC → CTQ

**Project:** AI-Assisted Safety Defect Triage (DMAIC + PMP)
**Stage Gate 1 (Define / Scope):** ✅ Approved 2026-12-22
**Data as of:** NHTSA complaints file server date 2026-12-22 10:20 GMT; recalls file 2026-12-22 08:04 GMT

> **Number provenance.** Every figure in this document comes from a saved script output:
> - `data/processed/audit_summary.json` (Day 1)
> - `data/processed/slice_profile.json` (`src/extract_slice.py`)
> - `data/processed/sample_manifest.json` (`src/prepare_sample.py`)
> - `data/processed/baseline_predictions_slice.json` (`src/baseline_rules.py --predict-only`)
>
> Targets are labeled **target** and are goals, not measurements. No ROI figure is claimed
> until it has been measured.

---

## 1. Executive summary (plain English)

NHTSA has received **1,642,027 unique vehicle-safety complaints** since 1995. Each one is a
consumer's free-text story with a few checkboxes (crash, fire, injury, death). This project
builds and tests an AI-assisted triage process that reads those stories and routes the ones
that describe a real safety hazard to a human reviewer quickly. It is designed so that it
**does not miss hazards**, even when the consumer ticked no checkbox.

We test it on a locked, auditable cohort: **2,572 complaints about three 2021 vehicles**:
the Jeep Wrangler, RAM 1500 and Ford Bronco Sport.

---

## 2. Project Charter

### 2.1 Business case
- **Volume:** the national complaint file holds 1,642,027 unique complaints after deduplication
  (2,280,952 raw rows). Reading narratives by hand doesn't scale.
- **Checkboxes miss most of the signal:** in the 2021 cohort, **2,428 of 2,572 complaints
  (94.4%)** have no structured safety flag (CRASH ≠ Y, FIRE ≠ Y, no injuries or deaths).
  Any hazard in those complaints lives only in the narrative text.
- **Keyword rules over-route:** a transparent rules-only baseline (`src/baseline_rules.py`)
  marks **1,529 of 2,572 (59.4%)** as P1/P2 safety-critical. That review load is too heavy to
  be useful. We don't yet know how many of those are correct; that is measured against the
  human Golden Set (Day 3).
- **Value hypothesis (to be measured, not claimed):** a hybrid rules + LLM triage can keep
  hazard recall at least as high as the rules baseline while sending far fewer records to
  human review, at a known cost per 1,000 complaints.

### 2.2 Problem statement
For the 2021 Jeep Wrangler, RAM 1500 and Ford Bronco Sport, NHTSA received **2,572 unique
complaints** between **2020-10-20 and 2026-12-20**. Of these, **94.4% carry no structured
safety flag**. The structured data also fails to connect complaints to the urgent recalls:

| Advisory recall (vehicle-level link) | Advisory | Complaints matching the recall's exact component | Complaints in the same top-level system |
|---|---|---|---|
| 26V340000: Bronco Sport front lower ball joint | DO_NOT_DRIVE | 0 | 24 |
| 21V037000: RAM 1500 brake master cylinder push-rod clip | DO_NOT_DRIVE | 0 | 19 |
| 23V787000: Wrangler PHEV high-voltage battery | PARK_OUTSIDE | 2 | 317 |
| 25V741000: Wrangler 4xe high-voltage battery | PARK_OUTSIDE | 2 | 317 |
| 26V363000: Wrangler electric-hydraulic steering pump wiring | PARK_OUTSIDE | 0 | 258 |

Today, the evidence that a complaint describes an urgent hazard is in **unstructured
narrative text**. Checkbox flags, component codes and recall linkage don't surface it reliably.

**Scope notes surfaced by the profile:**
- 21V037000 covers only "Ram 1500 Classic SLT" trucks, which NHTSA files under model
  `1500`, so the vehicle-level link overstates exposure.
- The Wrangler battery campaigns cover only plug-in hybrids (4xe). Just 5 complaints use the
  separate model name `WRANGLER 4XE`, and they are out of scope.

### 2.3 Goal statement (targets, to be confirmed at the Measure gate)
By the end of Day 6, build and evaluate a hybrid triage pipeline on the cohort that
**holds P1/P2 critical-signal recall ≥ 0.95** on the human Golden Set and **cuts the
human-review routing rate below the rules-only baseline's 59.4%**, with every LLM output
schema-validated (or failed closed to human review) and cost and latency measured.

| KPI | Definition | Baseline | Target |
|---|---|---|---|
| **P1/P2 critical-signal recall** (primary CTQ) | Gold P1/P2 records predicted P1/P2 | Rules baseline: measured Day 3 | **≥ 0.95** (false-negative rate ≤ 5%) |
| **Hidden-hazard recall** | Gold P1/P2 with no structured flag, predicted P1/P2 | Measured Day 3 | **≥ 0.90** |
| **HITL routing rate** | Share of cohort sent to human review | Rules baseline 59.4% (1,529 / 2,572) | **Below 59.4%**; numeric target set at Measure gate |
| **P1/P2 precision** | Predicted P1/P2 that are gold P1/P2 | Measured Day 3 | Higher than the rules baseline |
| **Severity macro-F1** | Four-tier agreement with the Golden Set | Measured Day 3 | Higher than the rules baseline |
| **Label repeatability (MSA)** | Intra-rater kappa, 40-item blind re-label | n/a | Severity κ ≥ 0.75 **and** binary κ ≥ 0.75 |
| **Schema validity** | LLM outputs passing Pydantic, or failed closed to HITL | n/a | **100%** handled; 0 silent failures |
| **Cost & latency** | LLM $ per 1,000 complaints; p95 seconds per record | n/a | Measured and reported at Improve |

### 2.4 Scope

| In scope | Out of scope |
|---|---|
| Complaints for **2021 JEEP WRANGLER (974), 2021 RAM 1500 (704) and 2021 FORD BRONCO SPORT (894)**: 2,572 unique ODINOs, exact MAKETXT/MODELTXT/YEARTXT match | Other makes, models and model years; adjacent names such as `WRANGLER 4XE` (5 complaints) |
| Post-2010 recalls for those 3 vehicles: 45 campaigns, 56 campaign × component rows | Pre-2010 recalls, NHTSA investigations (PE/EA), TSBs, EWR data |
| Severity tier (P1–P4) + primary hazard category (F/C/P/E/S/O) per complaint | Root-cause engineering, defect determinations, legal or regulatory conclusions |
| Rules fast path → LLM structured JSON (`claude-haiku-5-5`, optional `claude-sonnet-5-6` escalation) → Pydantic → HITL queue | Production deployment, real-time NHTSA feeds, any user-facing app |
| 200-item human Golden Set + 40-item blind MSA re-label | Any automatic or LLM-generated ground-truth labels |

### 2.5 Asymmetric risk rule (governing principle)
> **A missed true safety hazard (false negative) costs more than sending an extra record to
> human review (false positive).**

What follows from this rule:
1. The **primary CTQ is critical-signal recall**. Precision and routing rate matter only
   once the recall target is met.
2. **Fail closed.** Any LLM error, timeout, invalid JSON or schema failure sends the record
   to the HITL queue. It is never auto-cleared.
3. The labeling rubric resolves adjacent-tier doubt **upward** (`evals/labeling_rubric.md`,
   TB-1).
4. The eval gate (`.claude/rules/eval-gate.md`) blocks any change that lowers P1/P2 recall
   below target, whatever it gains elsewhere.

### 2.6 Six-day stage-gate timeline

```mermaid
gantt
    title Six-Day DMAIC Stage-Gate Plan (2021 Three-Vehicle Cohort)
    dateFormat YYYY-MM-DD
    axisFormat %b %d
    section Define
    Day 1 - Ingest + data audit (done)            :done, d1, 2026-12-22, 1d
    Gate 1 - Scope approved                       :milestone, done, g1, 2026-12-22, 0d
    section Measure
    Day 2 - Slice, rubric, sample, tools (done)   :done, d2, 2026-12-22, 1d
    Day 3 - Human Golden Set (200) + baseline score :d3, 2026-12-23, 1d
    Gate 2 - Measure (labels + baseline)          :milestone, g2, 2026-12-24, 0d
    section Analyze
    Day 4 - Failure Pareto, FMEA, root causes     :d4, 2026-12-24, 1d
    Gate 3 - Analyze                              :milestone, g3, 2026-12-25, 0d
    section Improve
    Day 5 - Hybrid pipeline + eval gate           :d5, 2026-12-25, 1d
    Day 5 - Blind MSA re-label (48h or more after labeling) :d5m, 2026-12-25, 1d
    Gate 4 - Improve (eval + MSA pass)            :milestone, g4, 2026-12-26, 0d
    section Control
    Day 6 - SPC, control plan, CI gate, exec summary :d6, 2026-12-26, 1d
    Gate 5 - Close-out                            :milestone, g5, 2026-12-27, 0d
```

| Gate | Exit criteria |
|---|---|
| **G1 Define** ✅ | Cohort locked (2,572 ODINOs); dedup rules approved; charter signed off |
| **G2 Measure** | 200 human labels in `evals/golden_set.jsonl`; baseline scored (`baseline_eval.md`); KPI baselines filled in |
| **G3 Analyze** | Pareto of baseline false negatives; FMEA with RPNs; prioritized root causes |
| **G4 Improve** | Hybrid pipeline beats the baseline on routing rate while meeting the recall target; `pytest evals/test_triage_eval.py` passes; **MSA gate passes** |
| **G5 Control** | SPC charts with control limits; control plan; CI eval gate; executive summary with measured ROI inputs only |

The blind MSA re-label needs at least 48 hours between labeling trials, so it falls on Day 5.
Until MSA passes, every Golden-Set-based metric is marked **provisional**.

---

## 3. SIPOC

| Suppliers | Inputs | Process | Outputs | Customers |
|---|---|---|---|---|
| NHTSA Office of Defects Investigation (ODI) | `FLAT_CMPL.zip` + `CMPL.txt` (51 fields) | 1. Ingest and validate the schema against the dictionaries | Validated Parquet (raw + ODINO-dedup) | Safety analysts / defect reviewers |
| Consumers filing complaints (VOQ) | Complaint narratives (CDESCR), structured flags | 2. Audit data quality, slice the cohort | Data audit + slice profile | Program leadership (exec sponsor) |
| Manufacturers (Part 573 reports) | `FLAT_RCL_POST_2010.zip` + `RCL.txt` (29 fields, incl. DO_NOT_DRIVE / PARK_OUTSIDE) | 3. Deterministic fast-path rules | Severity tier + hazard category per complaint | LSSBB / PMP reviewers (auditability) |
| Anthropic API (`claude-haiku-5-5`, `claude-sonnet-5-6`) | Rubric v1.0, prompt, Pydantic schema | 4. LLM structured JSON for ambiguous records → Pydantic validation | HITL review queue (fail-closed) | Human HITL reviewer |
| Human labeler | 200-item Golden Set, 40-item MSA re-label | 5. HITL review → evaluation gate → SPC monitoring | Eval report, MSA report, SPC charts, cost/latency log | Recruiters / portfolio audience |

```mermaid
flowchart LR
    S["Suppliers (NHTSA ODI, consumers, manufacturers, Anthropic API, labeler)"] --> I["Inputs (complaints, recalls, dictionaries, rubric)"]
    I --> P1["Ingest + schema check"]
    P1 --> P2["Audit + cohort slice"]
    P2 --> P3["Fast-path rules"]
    P3 --> P4["LLM JSON (ambiguous only) + Pydantic"]
    P4 --> P5["HITL queue + eval gate + SPC"]
    P5 --> O["Outputs (tier + category, review queue, eval / MSA / SPC reports)"]
    O --> C["Customers (safety analysts, leadership, LSSBB / PMP reviewers)"]
```

---

## 4. VOC → CTQ tree

```mermaid
flowchart LR
    V1["VOC: Never miss a real hazard"] --> D1["Driver: sensitivity on safety-critical records"]
    D1 --> Q1["CTQ: P1/P2 recall at least 0.95"]
    D1 --> Q2["CTQ: hidden-hazard recall at least 0.90"]
    V2["VOC: Don't bury reviewers in noise"] --> D2["Driver: routing efficiency"]
    D2 --> Q3["CTQ: HITL routing rate below 59.4% (rules baseline)"]
    D2 --> Q4["CTQ: P1/P2 precision above rules baseline"]
    V3["VOC: Trust the ground truth"] --> D3["Driver: label repeatability"]
    D3 --> Q5["CTQ: MSA severity and binary kappa at least 0.75"]
    V4["VOC: Auditable and reproducible"] --> D4["Driver: traceability + fail-closed design"]
    D4 --> Q6["CTQ: 100% of LLM outputs schema-valid or routed to HITL"]
    D4 --> Q7["CTQ: every reported number traced to a saved script output"]
    V5["VOC: Affordable at national scale"] --> D5["Driver: LLM only where rules are unsure"]
    D5 --> Q8["CTQ: cost per 1,000 complaints and p95 latency measured and reported"]
```

---

## 5. Data rules & known data quirks

### 5.1 Approved deduplication rules (Stage Gate 1)
NHTSA's complaint file has one row per **component** per complaint, so one complaint (ODINO)
can span several rows. Nationally, 437,326 ODINOs had more than one source row: 2,280,952 raw
rows became 1,642,027 unique ODINOs. In the cohort, 1,114 ODINOs had more than one source row.

| # | Rule |
|---|---|
| 1 | **One row per ODINO.** Scalar fields (make, model, year, dates, narrative, …) come from the first source row in file order |
| 2 | **COMPDESC is aggregated:** the distinct components are kept in first-seen order as `COMPDESC_LIST`, and joined with ` \| ` in `COMPDESC` |
| 3 | **CRASH / FIRE = 'Y' if any source row says 'Y'** (asymmetric risk: never drop a flag) |
| 4 | **INJURED / DEATHS = the highest value across source rows** (avoids double-counting the same people repeated per component) |

### 5.2 Multi-vehicle ODINO quirk (documented, not corrected)
`CMPL.txt` says an ODINO may repeat across **different products** only for complaints received
before **Dec 15, 2002**. The data disagrees:

| | Count |
|---|---|
| ODINOs spanning more than one make/model/year (national) | 41,913 |
| of which LDATE before 2002-12-15 (documented by NHTSA) | 12,064 |
| **of which LDATE on or after 2002-12-15 (undocumented)** | **29,849** |
| Multi-vehicle ODINOs inside the 2021 cohort | 9 |

Under rule 1, these ODINOs keep their **first vehicle**. In the cohort this affects only 9
records, which is immaterial, but it is recorded here as a known limitation. A national roll-out
would need a per-vehicle split.

### 5.3 Other audit flags carried forward
- `YEARTXT == '9999'` (unknown model year): 38,580 complaints nationally (2.35%). None in the
  cohort, by construction.
- FAILDATE: 80,226 blank and 4,617 implausible (before 1949 or in the future) nationally.
  690 complaints have a negative DATEA − FAILDATE lag. In the cohort, 0 FAILDATEs are
  invalid and 0 lags are negative.
- Cohort reporting lag (DATEA − FAILDATE): median **9 days**, p90 **250 days**, p99
  **1,204.5 days**.
- Recall rows repeat once per manufacturer part number: 107 cohort rows collapse to 56
  campaign × component rows.
