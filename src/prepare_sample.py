"""Draw the reproducible stratified labeling sample (200 ODINOs) and the 40-row blind MSA subset.

Inputs : data/processed/slice_complaints.parquet
Outputs: data/processed/labeling_queue.jsonl   (200 rows, shuffled, seed 42)
         data/processed/msa_queue.jsonl        (40 rows from the 200, shuffled, seed 4242;
                                                no labels, no stratum, no keyword hints)
         data/processed/sample_manifest.json   (design + achieved cell counts)

Design (Stage Gate 1 brief):
  * Vehicles: proportional to slice volume, clamped to 65-75 per vehicle (strict
    proportional would give RAM 1500 only ~55).
  * Strata:  FLAGGED    ~45  CRASH=Y or FIRE=Y or INJURED>0 or DEATHS>0
             KEYWORD    ~65  unflagged, narrative matches a candidate safety keyword
             BACKGROUND ~90  unflagged, no keyword match (hidden-hazard / edge-case test)
  The keyword list is a SAMPLING device only. It assigns no label, and the human labeler
  never sees the stratum.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (COHORT, LABELING_QUEUE, MSA_QUEUE, PROCESSED, SLICE_COMPLAINTS,  # noqa: E402
                    is_unflagged, keep_temp_local)

SEED = 42
MSA_SEED = 4242
N_TOTAL = 200
N_MSA = 40
STRATA_TARGETS = {"FLAGGED": 45, "KEYWORD": 65, "BACKGROUND": 90}
VEHICLE_BOUNDS = (65, 75)

# Candidate safety keywords from the brief, with common inflections. Case-insensitive,
# matched on word boundaries.
KEYWORD_PATTERNS = {
    "smoke": r"\bsmok(?:e|es|ed|ing|y)\b",
    "fire": r"\bfires?\b",
    "stall": r"\bstall(?:s|ed|ing)?\b",
    "shut off": r"\bshut(?:s|ting)?\s*(?:off|down)\b",
    "brake": r"\bbrak(?:e|es|ed|ing)\b",
    "steering": r"\bsteer(?:ing)?\b",
    "leak": r"\bleak(?:s|ed|ing|age)?\b",
    "melt": r"\bmelt(?:s|ed|ing)?\b",
    "burn": r"\bburn(?:s|ed|ing|t)?\b",
    "loss of power": r"\b(?:loss|lost|loses|losing)\s+(?:of\s+)?(?:all\s+)?(?:motive\s+)?power\b",
    "rollaway": r"\broll(?:ed|s)?[\s-]?away\b",
    "airbag": r"\bair[\s-]?bags?\b",
    "tow": r"\btow(?:s|ed|ing)?\b",
}
KEYWORD_RE = {k: re.compile(p, re.IGNORECASE) for k, p in KEYWORD_PATTERNS.items()}


def keyword_hits(text: str) -> list[str]:
    return [k for k, rx in KEYWORD_RE.items() if rx.search(text or "")]


def largest_remainder(weights: dict[str, float], total: int, caps: dict[str, int] | None = None) -> dict[str, int]:
    """Integer allocation of `total` proportional to weights, never exceeding caps."""
    caps = caps or {k: total for k in weights}
    alloc = {k: 0 for k in weights}
    remaining, active = total, {k for k in weights if caps[k] > 0}
    while remaining > 0 and active:
        wsum = sum(weights[k] for k in active)
        raw = {k: remaining * weights[k] / wsum for k in active}
        step = {k: min(int(np.floor(raw[k])), caps[k] - alloc[k]) for k in active}
        if sum(step.values()) == 0:  # hand out singles by largest remainder
            for k in sorted(active, key=lambda k: raw[k] - np.floor(raw[k]), reverse=True):
                if remaining and alloc[k] < caps[k]:
                    alloc[k] += 1
                    remaining -= 1
        else:
            for k, s in step.items():
                alloc[k] += s
                remaining -= s
        active = {k for k in active if alloc[k] < caps[k]}
    if remaining:
        raise ValueError(f"cannot allocate {total}: caps too small {caps}")
    return alloc


def vehicle_targets(counts: dict[str, int], total: int, lo: int, hi: int) -> dict[str, int]:
    """Proportional allocation clamped to [lo, hi] per vehicle.

    Each pass pins only the vehicle furthest outside the band, then re-spreads the rest.
    """
    assert lo * len(counts) <= total <= hi * len(counts), "bounds infeasible"
    fixed: dict[str, int] = {}
    while True:
        free = {k: v for k, v in counts.items() if k not in fixed}
        alloc = largest_remainder({k: float(v) for k, v in free.items()}, total - sum(fixed.values()))
        gaps = {k: (lo - a if a < lo else a - hi) for k, a in alloc.items() if a < lo or a > hi}
        if not gaps:
            return {**fixed, **alloc}
        worst = max(gaps, key=gaps.get)
        fixed[worst] = lo if alloc[worst] < lo else hi


def build(seed: int = SEED, msa_seed: int = MSA_SEED) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    df = pd.read_parquet(SLICE_COMPLAINTS, columns=[
        "ODINO", "VEHICLE", "COMPDESC_LIST", "CRASH", "FIRE", "INJURED", "DEATHS", "FAILDATE",
        "LDATE", "MILES", "VEH_SPEED", "CDESCR"])
    df["INJURED"] = df["INJURED"].fillna(0).astype(int)
    df["DEATHS"] = df["DEATHS"].fillna(0).astype(int)
    df["unflagged"] = [is_unflagged(c, f, i, d) for c, f, i, d in
                       zip(df["CRASH"], df["FIRE"], df["INJURED"], df["DEATHS"])]
    df["keyword_hits"] = df["CDESCR"].map(keyword_hits)
    df["stratum"] = np.where(~df["unflagged"], "FLAGGED",
                             np.where(df["keyword_hits"].str.len() > 0, "KEYWORD", "BACKGROUND"))
    df = df.sort_values("ODINO").reset_index(drop=True)  # deterministic order before sampling

    vehicles = [v["vehicle"] for v in COHORT]
    veh_counts = df["VEHICLE"].value_counts().to_dict()
    v_target = vehicle_targets({v: veh_counts[v] for v in vehicles}, N_TOTAL, *VEHICLE_BOUNDS)
    avail = df.groupby(["stratum", "VEHICLE"]).size().unstack(fill_value=0)

    # FLAGGED and KEYWORD cells follow the vehicle shares (capped by availability);
    # BACKGROUND absorbs the remainder so vehicle totals land exactly on target.
    cells: dict[tuple[str, str], int] = {}
    for stratum in ("FLAGGED", "KEYWORD"):
        a = largest_remainder({v: float(v_target[v]) for v in vehicles}, STRATA_TARGETS[stratum],
                              caps={v: int(avail.loc[stratum, v]) for v in vehicles})
        cells.update({(stratum, v): n for v, n in a.items()})
    for v in vehicles:
        need = v_target[v] - cells[("FLAGGED", v)] - cells[("KEYWORD", v)]
        assert 0 <= need <= avail.loc["BACKGROUND", v], f"background shortfall for {v}"
        cells[("BACKGROUND", v)] = need

    rng = np.random.default_rng(seed)
    picks = []
    for (stratum, v), n in cells.items():
        pool = df[(df["stratum"] == stratum) & (df["VEHICLE"] == v)]
        idx = rng.choice(pool.index.to_numpy(), size=n, replace=False)
        picks.append(df.loc[np.sort(idx)])
    sample = pd.concat(picks)
    sample = sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)  # blind order
    sample["queue_pos"] = np.arange(1, len(sample) + 1)
    assert sample["ODINO"].is_unique and len(sample) == N_TOTAL

    # MSA subset: proportional across strata, drawn and shuffled with a different seed.
    s_counts = sample["stratum"].value_counts().to_dict()
    msa_alloc = largest_remainder({k: float(v) for k, v in s_counts.items()}, N_MSA)
    mrng = np.random.default_rng(msa_seed)
    msa_parts = [sample.loc[mrng.choice(sample.index[sample["stratum"] == s].to_numpy(), n, replace=False)]
                 for s, n in sorted(msa_alloc.items())]
    msa = pd.concat(msa_parts).sample(frac=1.0, random_state=msa_seed).reset_index(drop=True)
    msa["msa_id"] = [f"M{i:02d}" for i in range(1, len(msa) + 1)]

    manifest = {
        "seed": seed, "msa_seed": msa_seed, "n_total": N_TOTAL, "n_msa": N_MSA,
        "slice_rows": int(len(df)),
        "vehicle_bounds": VEHICLE_BOUNDS, "vehicle_targets": v_target,
        "strata_targets": STRATA_TARGETS,
        "population_by_stratum_vehicle": {s: {v: int(avail.loc[s, v]) for v in vehicles} for s in avail.index},
        "sample_by_stratum_vehicle": {s: {v: int(cells[(s, v)]) for v in vehicles} for s in STRATA_TARGETS},
        "msa_by_stratum": {k: int(v) for k, v in msa_alloc.items()},
        "keyword_patterns": KEYWORD_PATTERNS,
    }
    return sample, msa, manifest


def to_record(row: pd.Series, *, blind: bool) -> dict:
    rec = {
        "odino": row["ODINO"], "vehicle": row["VEHICLE"],
        "compdesc_list": [str(c) for c in row["COMPDESC_LIST"]],
        "crash": row["CRASH"], "fire": row["FIRE"],
        "injured": int(row["INJURED"]), "deaths": int(row["DEATHS"]),
        "faildate": row["FAILDATE"], "ldate": row["LDATE"],
        "miles": row["MILES"], "veh_speed": row["VEH_SPEED"],
        "cdescr": row["CDESCR"],
    }
    if blind:
        return {"msa_id": row["msa_id"], **rec}
    return {"queue_pos": int(row["queue_pos"]), **rec, "stratum": row["stratum"],
            "keyword_hits": list(row["keyword_hits"])}


def write_jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=PROCESSED, help="output folder (tests use .tmp/)")
    args = ap.parse_args()
    keep_temp_local()
    sample, msa, manifest = build()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    q_path = args.out_dir / LABELING_QUEUE.name
    m_path = args.out_dir / MSA_QUEUE.name
    write_jsonl(q_path, [to_record(r, blind=False) for _, r in sample.iterrows()])
    write_jsonl(m_path, [to_record(r, blind=True) for _, r in msa.iterrows()])
    (args.out_dir / "sample_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Wrote {q_path} ({len(sample)} rows) and {m_path} ({len(msa)} rows)")
    print("\nSample by stratum x vehicle (population in parentheses):")
    pop = manifest["population_by_stratum_vehicle"]
    vehicles = [v["vehicle"] for v in COHORT]
    print(f"  {'stratum':<11}" + "".join(f"{v:>28}" for v in vehicles) + f"{'total':>8}")
    for s, row in manifest["sample_by_stratum_vehicle"].items():
        cells = "".join(f"{f'{row[v]} ({pop[s][v]})':>28}" for v in vehicles)
        print(f"  {s:<11}{cells}{sum(row.values()):>8}")
    print(f"  {'total':<11}" + "".join(f"{manifest['vehicle_targets'][v]:>28}" for v in vehicles) + f"{N_TOTAL:>8}")
    print(f"\nMSA subset by stratum: {manifest['msa_by_stratum']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
