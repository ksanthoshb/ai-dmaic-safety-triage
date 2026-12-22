"""Deterministic rules-only triage baseline (no LLM). This is the Measure-phase reference point.

    python src/baseline_rules.py                 # score against evals/golden_set.jsonl
    python src/baseline_rules.py --predict-only  # predict the whole slice (distribution only;
                                                 #   no accuracy claims without labels)

How it works:
  1. Structured flags: CRASH=Y, FIRE=Y, INJURED>0 or DEATHS>0 -> P1_CRITICAL.
  2. Transparent keyword rules on CDESCR, checked from highest to lowest severity
     (P1 -> P2 -> P3). The first tier with a hit wins, so the baseline errs high
     (asymmetric risk rule).
  3. Anything that hits no rule -> P4_LOW.
  Category: the category of the winning rule. When the tier was set by a structured flag
  alone, the category comes from narrative keywords, then COMPDESC, then a default.

Outputs (default data/processed/): baseline_eval.json, baseline_eval.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CATEGORIES, CRITICAL, GOLDEN_SET, LABELING_QUEUE, PROCESSED,  # noqa: E402
                    SEVERITIES, SLICE_COMPLAINTS, keep_temp_local)

DRIVING = r"(?:while driving|while (?:i was )?(?:on the )?(?:highway|interstate|freeway)|on the (?:highway|interstate|freeway)|" \
          r"in traffic|at (?:highway )?speeds?|\d{2,3}\s*mph|while (?:in )?motion|while accelerating|merging|intersection)"

# (rule_id, severity, category, regex). Order within a tier = category priority.
RULES: list[tuple[str, str, str, str]] = [
    # ---- P1: active thermal event, loss of control / motive power while moving, rollaway
    ("P1_fire_smoke", "P1_CRITICAL", "F", r"\b(?:caught (?:on )?fire|on fire|fire|flames?|engulfed|smok(?:e|ing|ed))\b"),
    ("P1_rollaway", "P1_CRITICAL", "C", r"\broll(?:ed|s|ing)?[\s-]?away\b|\brolled (?:back|forward|down|into)\b"),
    ("P1_brake_loss", "P1_CRITICAL", "C",
     r"\b(?:brakes? (?:failed|fail|went out|gave out|did not work|didn'?t work|stopped working|not working)|"
     r"no brakes|lost (?:all )?brak(?:es|ing)|loss of brak(?:es|ing)|pedal (?:went|goes|sank) (?:to the )?floor)\b"),
    ("P1_steering_loss", "P1_CRITICAL", "C",
     r"\b(?:lost (?:all )?(?:power )?steering|loss of (?:power )?steering|steering (?:locked|lock(?:ed)? up|failed|went out|gave out)|"
     r"no steering|could not steer|couldn'?t steer|death wobble|lost control|loss of control)\b"),
    ("P1_power_loss_moving", "P1_CRITICAL", "P",
     rf"(?:\b(?:stall(?:ed|s|ing)?|shut (?:off|down)|shuts (?:off|down)|died|lost (?:all )?(?:motive )?power|loss of (?:motive )?power|"
     rf"no power|went into limp mode|limp mode)\b.{{0,80}}{DRIVING}|{DRIVING}.{{0,80}}\b(?:stall(?:ed|s|ing)?|shut (?:off|down)|"
     rf"shuts (?:off|down)|died|lost (?:all )?(?:motive )?power|loss of (?:motive )?power|no power|limp mode)\b)"),
    ("P1_airbag_deploy", "P1_CRITICAL", "S", r"\bair ?bags? (?:deployed|went off|inflated)\b"),
    # ---- P2: safety-relevant degradation, no active loss of control yet
    ("P2_fuel_leak_odor", "P2_HIGH", "F", r"\b(?:fuel|gas(?:oline)?|diesel) (?:leak|leaking|smell|odor|odour)|smell(?:s|ed)? (?:of |like )?(?:fuel|gas(?:oline)?)\b"),
    ("P2_thermal_electrical", "P2_HIGH", "F", r"\b(?:melt(?:ed|ing|s)?|burn(?:ing|t|ed)? (?:smell|odor|odour)|smell(?:s|ed)? (?:of |like )?burn(?:ing|t)|overheat(?:ed|ing|s)?|scorch(?:ed)?)\b"),
    ("P2_electrical_short", "P2_HIGH", "E", r"\b(?:short(?:ed)?(?: circuit| out)|sparks?|sparking|arcing)\b"),
    ("P2_airbag_srs", "P2_HIGH", "S", r"\b(?:air ?bag|srs|restraint)s? (?:warning |light|lamp|indicator|fault|malfunction|message|not deploy|did not deploy|failed to deploy)|\bair ?bag\b"),
    ("P2_brake_degraded", "P2_HIGH", "C", r"\b(?:brak(?:e|es|ing)|abs)\b"),
    ("P2_steering_degraded", "P2_HIGH", "C", r"\b(?:steering|wobble|wander(?:s|ing)?|pulls? to|ball joint|tie rod|control arm)\b"),
    ("P2_stall_power", "P2_HIGH", "P", r"\b(?:stall(?:s|ed|ing)?|shut(?:s|ting)? (?:off|down)|loss of (?:motive )?power|lost power|limp mode|die[sd] (?:while|at|when))\b"),
    ("P2_adas_braking", "P2_HIGH", "E", r"\b(?:phantom brak(?:e|ing)|automatic emergency brak(?:e|ing)|aeb|collision (?:warning|mitigation))\b"),
    ("P2_visibility_structure", "P2_HIGH", "S", r"\b(?:windshield (?:cracked|shattered)|moon ?roof|sun ?roof|seat ?belt|hood (?:flew|opened)|tailgate opened)\b"),
    ("P2_tow", "P2_HIGH", "P", r"\b(?:towed|tow truck)\b"),
    # ---- P3: functional / drivability without a clear immediate hazard
    ("P3_powertrain", "P3_MODERATE", "P", r"\b(?:transmission|shudder(?:s|ing)?|shift(?:s|ing|ed)?|clutch|engine|check engine|misfire|rough idle|hesitat(?:e|es|ion|ing))\b"),
    ("P3_electrical", "P3_MODERATE", "E", r"\b(?:battery|batteries|infotainment|radio|screen|display|uconnect|sync|camera|sensor|warning light|software|start(?:ing)? issue|won'?t start|no start)\b"),
    ("P3_body", "P3_MODERATE", "O", r"\b(?:door|window|hvac|a/?c|air condition(?:ing|er)|heater|leak(?:s|ing)?|water)\b"),
]
COMPILED = [(rid, sev, cat, re.compile(rx, re.IGNORECASE)) for rid, sev, cat, rx in RULES]

COMPDESC_CATEGORY = [  # first prefix match wins
    ("FUEL", "F"), ("ENGINE AND ENGINE COOLING:EXHAUST", "F"),
    ("SERVICE BRAKES", "C"), ("PARKING BRAKE", "C"), ("STEERING", "C"), ("SUSPENSION", "C"),
    ("WHEELS", "C"), ("TIRES", "C"), ("ELECTRONIC STABILITY", "C"),
    ("POWER TRAIN", "P"), ("ENGINE", "P"), ("VEHICLE SPEED CONTROL", "P"),
    ("ELECTRICAL", "E"), ("FORWARD COLLISION", "E"), ("LANE DEPARTURE", "E"), ("BACK OVER", "E"),
    ("EXTERIOR LIGHTING", "E"), ("ADAPTIVE", "E"),
    ("AIR BAGS", "S"), ("SEAT BELTS", "S"), ("SEATS", "S"), ("STRUCTURE", "S"), ("VISIBILITY", "S"),
    ("LATCHES", "S"), ("CHILD SEAT", "S"),
]


def category_from_compdesc(comps: list[str]) -> str | None:
    for c in comps:
        cu = c.strip().upper()
        for prefix, cat in COMPDESC_CATEGORY:
            if cu.startswith(prefix):
                return cat
    return None


def classify(cdescr: str, compdesc_list: list[str], crash: str, fire: str, injured: int, deaths: int) -> dict:
    text = " ".join((cdescr or "").split())
    hits = [(rid, sev, cat) for rid, sev, cat, rx in COMPILED if rx.search(text)]
    struct = []
    if fire == "Y":
        struct.append(("FLAG_fire", "F"))
    if crash == "Y":
        struct.append(("FLAG_crash", None))
    if int(injured or 0) > 0 or int(deaths or 0) > 0:
        struct.append(("FLAG_injury_death", None))

    if struct:
        severity = "P1_CRITICAL"
        flag_cat = next((c for _, c in struct if c), None)
        text_cat = hits[0][2] if hits else None
        category = flag_cat or text_cat or category_from_compdesc(compdesc_list) or "C"
        fired = [s for s, _ in struct] + [h[0] for h in hits]
    elif hits:
        best = min(SEVERITIES.index(h[1]) for h in hits)
        tier_hits = [h for h in hits if SEVERITIES.index(h[1]) == best]
        severity = tier_hits[0][1]
        category = tier_hits[0][2]
        fired = [h[0] for h in hits]
    else:
        severity = "P4_LOW"
        category = "O"
        fired = []
    return {"pred_severity": severity, "pred_category": category, "rules_fired": fired}


# ------------------------------------------------------------------------ scoring
def load_items(queue_path: Path) -> dict[str, dict]:
    with open(queue_path, encoding="utf-8") as fh:
        return {r["odino"]: r for r in map(json.loads, filter(str.strip, fh))}


def score(golden: list[dict], items: dict[str, dict]) -> dict:
    rows = []
    for g in golden:
        it = items.get(g["odino"])
        if it is None:
            raise KeyError(f"golden ODINO {g['odino']} not in labeling queue")
        p = classify(it["cdescr"], it["compdesc_list"], it["crash"], it["fire"], it["injured"], it["deaths"])
        rows.append({"odino": g["odino"], "vehicle": g["vehicle"], "gold_severity": g["severity"],
                     "gold_category": g["category"], "hidden_hazard": bool(g["hidden_hazard"]), **p})
    df = pd.DataFrame(rows)
    gold_crit = df["gold_severity"].isin(CRITICAL)
    pred_crit = df["pred_severity"].isin(CRITICAL)
    cm = confusion_matrix(df["gold_severity"], df["pred_severity"], labels=SEVERITIES)
    p, r, f, s = precision_recall_fscore_support(df["gold_severity"], df["pred_severity"], labels=SEVERITIES,
                                                 average=None, zero_division=0)
    n_crit = int(gold_crit.sum())
    n_hh = int(df["hidden_hazard"].sum())
    tp = int((gold_crit & pred_crit).sum())
    fn = int((gold_crit & ~pred_crit).sum())
    fp = int((~gold_crit & pred_crit).sum())

    def failure_type(row) -> str:
        gc, pc_ = row["gold_severity"] in CRITICAL, row["pred_severity"] in CRITICAL
        if gc and not pc_:
            return "FALSE_NEGATIVE_CRITICAL"
        if pc_ and not gc:
            return "FALSE_POSITIVE_CRITICAL"
        if SEVERITIES.index(row["pred_severity"]) > SEVERITIES.index(row["gold_severity"]):
            return "UNDER_TRIAGE_TIER"
        return "OVER_TRIAGE_TIER"
    fails = df[df["gold_severity"] != df["pred_severity"]].copy()
    fails["failure_type"] = fails.apply(failure_type, axis=1)
    order = {"FALSE_NEGATIVE_CRITICAL": 0, "UNDER_TRIAGE_TIER": 1, "FALSE_POSITIVE_CRITICAL": 2, "OVER_TRIAGE_TIER": 3}
    fails = fails.sort_values(by="failure_type", key=lambda s: s.map(order))

    return {
        "n_scored": int(len(df)),
        "severity_labels": SEVERITIES,
        "confusion_matrix_rows_gold_cols_pred": cm.tolist(),
        "severity_macro_f1": float(f1_score(df["gold_severity"], df["pred_severity"], labels=SEVERITIES,
                                            average="macro", zero_division=0)),
        "severity_per_class": {lab: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                                     "support": int(s[i])} for i, lab in enumerate(SEVERITIES)},
        "category_macro_f1": float(f1_score(df["gold_category"], df["pred_category"], labels=list(CATEGORIES),
                                            average="macro", zero_division=0)),
        "critical_gold_n": n_crit,
        "critical_signal_recall_p1p2": (tp / n_crit) if n_crit else None,
        "false_negative_rate_p1p2": (fn / n_crit) if n_crit else None,
        "critical_false_negatives": fn,
        "critical_false_positives": fp,
        "critical_precision_p1p2": (tp / (tp + fp)) if (tp + fp) else None,
        "hidden_hazard_gold_n": n_hh,
        "hidden_hazard_recall": (float((df["hidden_hazard"] & pred_crit).sum()) / n_hh) if n_hh else None,
        "failures": fails[["failure_type", "odino", "vehicle", "gold_severity", "pred_severity", "gold_category",
                           "pred_category", "hidden_hazard", "rules_fired"]].to_dict(orient="records"),
    }


def fmt(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def report_md(m: dict, golden_path: Path) -> str:
    L = ["# Baseline (rules-only) Triage Evaluation", "",
         f"_Scored by `src/baseline_rules.py` against `{golden_path.as_posix()}` (n = {m['n_scored']})._", "",
         "## Headline metrics", "",
         "| metric | value |", "|---|---|",
         f"| P1/P2 critical-signal recall | {fmt(m['critical_signal_recall_p1p2'])} (gold critical n = {m['critical_gold_n']}) |",
         f"| P1/P2 false-negative rate | {fmt(m['false_negative_rate_p1p2'])} ({m['critical_false_negatives']} missed) |",
         f"| Hidden-hazard recall | {fmt(m['hidden_hazard_recall'])} (gold hidden hazards n = {m['hidden_hazard_gold_n']}) |",
         f"| P1/P2 precision | {fmt(m['critical_precision_p1p2'])} ({m['critical_false_positives']} extra routed) |",
         f"| Severity macro-F1 | {fmt(m['severity_macro_f1'])} |",
         f"| Category macro-F1 | {fmt(m['category_macro_f1'])} |", "",
         "## Severity confusion matrix (rows = gold, cols = predicted)", "",
         "| gold \\ pred | " + " | ".join(SEVERITIES) + " |", "|---|" + "---|" * len(SEVERITIES)]
    for lab, row in zip(SEVERITIES, m["confusion_matrix_rows_gold_cols_pred"]):
        L.append(f"| {lab} | " + " | ".join(str(v) for v in row) + " |")
    L += ["", "## Per-class severity", "", "| class | precision | recall | f1 | support |", "|---|---|---|---|---|"]
    for lab, v in m["severity_per_class"].items():
        L.append(f"| {lab} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['support']} |")
    L += ["", f"## Failure list ({len(m['failures'])} severity mismatches; critical false negatives first)", "",
          "| type | ODINO | vehicle | gold | pred | gold cat | pred cat | hidden hazard | rules fired |",
          "|---|---|---|---|---|---|---|---|---|"]
    for f in m["failures"]:
        L.append(f"| {f['failure_type']} | {f['odino']} | {f['vehicle']} | {f['gold_severity']} | {f['pred_severity']} | "
                 f"{f['gold_category']} | {f['pred_category']} | {f['hidden_hazard']} | {', '.join(f['rules_fired']) or '-'} |")
    return "\n".join(L) + "\n"


def predict_slice(out_dir: Path) -> None:
    df = pd.read_parquet(SLICE_COMPLAINTS, columns=["ODINO", "VEHICLE", "CDESCR", "COMPDESC_LIST", "CRASH", "FIRE",
                                                     "INJURED", "DEATHS"])
    preds = [classify(t, list(c), cr, fi, int(i or 0), int(d or 0)) for t, c, cr, fi, i, d in
             zip(df["CDESCR"], df["COMPDESC_LIST"], df["CRASH"], df["FIRE"], df["INJURED"].fillna(0), df["DEATHS"].fillna(0))]
    df = pd.concat([df[["ODINO", "VEHICLE"]], pd.DataFrame(preds)], axis=1)
    dist = df.groupby(["VEHICLE", "pred_severity"]).size().unstack(fill_value=0).reindex(columns=SEVERITIES, fill_value=0)
    out = {"n": int(len(df)), "pred_severity_by_vehicle": dist.to_dict(orient="index"),
           "pred_severity_total": df["pred_severity"].value_counts().reindex(SEVERITIES, fill_value=0).to_dict(),
           "note": "Prediction distribution only. Accuracy needs evals/golden_set.jsonl."}
    (out_dir / "baseline_predictions_slice.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golden", type=Path, default=GOLDEN_SET)
    ap.add_argument("--queue", type=Path, default=LABELING_QUEUE)
    ap.add_argument("--out-dir", type=Path, default=PROCESSED)
    ap.add_argument("--predict-only", action="store_true")
    args = ap.parse_args()
    keep_temp_local()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.predict_only:
        predict_slice(args.out_dir)
        return 0
    if not args.golden.exists() or not args.golden.read_text(encoding="utf-8").strip():
        print(f"No human labels yet at {args.golden}. Label first: python src/label_tool.py", file=sys.stderr)
        return 2
    with open(args.golden, encoding="utf-8") as fh:
        golden = [json.loads(l) for l in fh if l.strip()]
    m = score(golden, load_items(args.queue))
    m["golden_path"] = str(args.golden)
    (args.out_dir / "baseline_eval.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    md = report_md(m, args.golden)
    (args.out_dir / "baseline_eval.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
