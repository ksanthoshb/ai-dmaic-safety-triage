"""Shared constants and helpers for the Day 2+ pipeline (approved scope: Stage Gate 1)."""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
PROCESSED = REPO / "data" / "processed"
EVALS = REPO / "evals"
TMP = REPO / ".tmp"

# Stage Gate 1 (approved 2026-12-22): the 2021 Three-Vehicle Cohort.
# Exact match on MAKETXT / MODELTXT / YEARTXT after upper-casing and trimming, the same as
# the Day 1 audit. Adjacent variants (e.g. "WRANGLER 4XE", "WRANGLER UNLIMITED") are OUT
# of scope.
COHORT = [
    {"vehicle": "2021 JEEP WRANGLER", "MAKETXT": "JEEP", "MODELTXT": "WRANGLER", "YEARTXT": "2021", "expected": 974},
    {"vehicle": "2021 RAM 1500", "MAKETXT": "RAM", "MODELTXT": "1500", "YEARTXT": "2021", "expected": 704},
    {"vehicle": "2021 FORD BRONCO SPORT", "MAKETXT": "FORD", "MODELTXT": "BRONCO SPORT", "YEARTXT": "2021", "expected": 894},
]
EXPECTED_TOTAL = sum(v["expected"] for v in COHORT)  # 2,572

SLICE_COMPLAINTS = PROCESSED / "slice_complaints.parquet"
SLICE_RECALLS = PROCESSED / "slice_recalls.parquet"
LABELING_QUEUE = PROCESSED / "labeling_queue.jsonl"
MSA_QUEUE = PROCESSED / "msa_queue.jsonl"
GOLDEN_SET = EVALS / "golden_set.jsonl"
MSA_RELABEL = EVALS / "msa_relabel.jsonl"

SEVERITIES = ["P1_CRITICAL", "P2_HIGH", "P3_MODERATE", "P4_LOW"]
CRITICAL = {"P1_CRITICAL", "P2_HIGH"}
CATEGORIES = {
    "F": "Fire / Thermal / Fuel",
    "C": "Loss of Control / Brakes / Steering / Suspension",
    "P": "Powertrain / Stall / Loss of Motive Power",
    "E": "Electrical / Software / ADAS / Lighting",
    "S": "Structural / Airbag / Restraint / Visibility",
    "O": "Other / Non-Safety",
}
RUBRIC_VERSION = "1.0"


def keep_temp_local() -> None:
    """Keep temp/cache files in the repo's .tmp/ (D:), never C:."""
    TMP.mkdir(parents=True, exist_ok=True)
    for var in ("TEMP", "TMP", "TMPDIR"):
        os.environ[var] = str(TMP)


def vehicle_label(make: str, model: str, year: str) -> str:
    return f"{year.strip()} {make.strip().upper()} {model.strip().upper()}"


def is_unflagged(crash: str, fire: str, injured: int, deaths: int) -> bool:
    """True when no structured safety flag is set (CRASH!=Y, FIRE!=Y, INJURED==0, DEATHS==0)."""
    return crash != "Y" and fire != "Y" and int(injured or 0) == 0 and int(deaths or 0) == 0


def hidden_hazard(severity: str, crash: str, fire: str, injured: int, deaths: int) -> bool:
    """Safety-critical by the human label, with no structured flag set."""
    return severity in CRITICAL and is_unflagged(crash, fire, injured, deaths)
