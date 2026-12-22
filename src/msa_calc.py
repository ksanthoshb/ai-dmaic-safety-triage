"""Attribute Gage R&R: intra-rater repeatability (Golden Set vs blind MSA re-label).

    python src/msa_calc.py
    python src/msa_calc.py --golden X.jsonl --relabel Y.jsonl --out-dir .tmp/...   # tests

Joins evals/golden_set.jsonl (trial 1) and evals/msa_relabel.jsonl (trial 2, blind) on ODINO.
Reports:
  * exact % agreement on severity, category, and both
  * Cohen's kappa (severity, nominal), quadratic weighted kappa (severity, ordinal P1..P4)
  * binary kappa: safety-critical (P1/P2) vs non-critical (P3/P4)
  * category Cohen's kappa
  * the list of disagreements
Interpretation (project gate, AIAG / LSSBB attribute-agreement convention):
  kappa >= 0.85 STRONG, >= 0.75 ACCEPTABLE, otherwise FAIL.
The MSA gate passes only if BOTH the severity Cohen's kappa AND the binary critical kappa
are >= 0.75, because the critical/non-critical call drives routing under the asymmetric
risk rule.
Outputs (default evals/): msa_report.json, msa_report.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CATEGORIES, CRITICAL, EVALS, GOLDEN_SET, MSA_RELABEL, SEVERITIES  # noqa: E402

ACCEPTABLE, STRONG = 0.75, 0.85
MIN_N = 40
ORDINAL = {s: i + 1 for i, s in enumerate(SEVERITIES)}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def kappa(a: list, b: list, *, labels=None, weights=None) -> float | None:
    """Cohen's kappa. Defined as 1.0 for perfect agreement when only one class is
    present (sklearn returns nan there). None if undefined otherwise."""
    if not a:
        return None
    if all(x == y for x, y in zip(a, b)):
        return 1.0
    k = cohen_kappa_score(a, b, labels=labels, weights=weights)
    return None if k is None or (isinstance(k, float) and math.isnan(k)) else float(k)


def verdict(k: float | None) -> str:
    if k is None:
        return "UNDEFINED"
    return "STRONG" if k >= STRONG else "ACCEPTABLE" if k >= ACCEPTABLE else "FAIL"


def compute(golden: list[dict], relabel: list[dict]) -> dict:
    g = {r["odino"]: r for r in golden}
    pairs = [(g[r["odino"]], r) for r in relabel if r["odino"] in g]
    unmatched = [r.get("msa_id", r["odino"]) for r in relabel if r["odino"] not in g]
    n = len(pairs)
    s1 = [a["severity"] for a, _ in pairs]
    s2 = [b["severity"] for _, b in pairs]
    c1 = [a["category"] for a, _ in pairs]
    c2 = [b["category"] for _, b in pairs]
    b1 = [s in CRITICAL for s in s1]
    b2 = [s in CRITICAL for s in s2]

    def agree(x, y):
        return sum(i == j for i, j in zip(x, y)) / n if n else None

    sev_k = kappa(s1, s2, labels=SEVERITIES)
    qwk = kappa([ORDINAL[s] for s in s1], [ORDINAL[s] for s in s2], labels=list(ORDINAL.values()),
                weights="quadratic")
    bin_k = kappa(b1, b2, labels=[True, False])
    cat_k = kappa(c1, c2, labels=list(CATEGORIES))
    gate = sev_k is not None and bin_k is not None and sev_k >= ACCEPTABLE and bin_k >= ACCEPTABLE
    return {
        "n_pairs": n,
        "n_relabel_unmatched": len(unmatched),
        "unmatched_ids": unmatched,
        "sample_size_ok": n >= MIN_N,
        "agreement": {"severity": agree(s1, s2), "category": agree(c1, c2),
                      "severity_and_category": agree(list(zip(s1, c1)), list(zip(s2, c2))),
                      "critical_binary": agree(b1, b2)},
        "kappa": {
            "severity_cohen": {"value": sev_k, "verdict": verdict(sev_k)},
            "severity_quadratic_weighted": {"value": qwk, "verdict": verdict(qwk)},
            "critical_binary_p1p2": {"value": bin_k, "verdict": verdict(bin_k)},
            "category_cohen": {"value": cat_k, "verdict": verdict(cat_k)},
        },
        "thresholds": {"acceptable": ACCEPTABLE, "strong": STRONG},
        "msa_gate_pass": bool(gate),
        "gate_rule": "severity Cohen kappa >= 0.75 AND critical-binary kappa >= 0.75",
        "disagreements": [
            {"odino": a["odino"], "msa_id": b.get("msa_id"), "vehicle": a["vehicle"],
             "trial1": f"{a['severity']}/{a['category']}", "trial2": f"{b['severity']}/{b['category']}",
             "critical_flip": (a["severity"] in CRITICAL) != (b["severity"] in CRITICAL)}
            for a, b in pairs if (a["severity"], a["category"]) != (b["severity"], b["category"])],
    }


def report_md(m: dict) -> str:
    def f(x):
        return "n/a" if x is None else f"{x:.3f}"
    def pct(x):
        return "n/a" if x is None else f"{100 * x:.1f}%"
    L = ["# MSA: Attribute Gage R&R (Intra-Rater Repeatability)", "",
         f"_Computed by `src/msa_calc.py`: Golden Set (trial 1) vs blind re-label (trial 2). "
         f"Pairs n = {m['n_pairs']}{'' if m['sample_size_ok'] else f' (BELOW the planned {MIN_N})'}._", "",
         f"**MSA gate: {'PASS' if m['msa_gate_pass'] else 'FAIL'}** ({m['gate_rule']})", "",
         "| measure | value | verdict |", "|---|---|---|",
         f"| Exact agreement: severity | {pct(m['agreement']['severity'])} | |",
         f"| Exact agreement: category | {pct(m['agreement']['category'])} | |",
         f"| Exact agreement: severity + category | {pct(m['agreement']['severity_and_category'])} | |",
         f"| Agreement: critical (P1/P2) vs not | {pct(m['agreement']['critical_binary'])} | |"]
    names = {"severity_cohen": "Cohen's kappa: severity", "severity_quadratic_weighted": "Quadratic weighted kappa: severity",
             "critical_binary_p1p2": "Kappa: critical P1/P2 vs P3/P4", "category_cohen": "Cohen's kappa: category"}
    for k, v in m["kappa"].items():
        L.append(f"| {names[k]} | {f(v['value'])} | {v['verdict']} |")
    L += ["", f"Thresholds: >= {STRONG} STRONG, >= {ACCEPTABLE} ACCEPTABLE, otherwise FAIL.", "",
          f"## Disagreements ({len(m['disagreements'])})", "",
          "| ODINO | MSA id | vehicle | trial 1 | trial 2 | critical flip |", "|---|---|---|---|---|---|"]
    for d in m["disagreements"]:
        L.append(f"| {d['odino']} | {d['msa_id']} | {d['vehicle']} | {d['trial1']} | {d['trial2']} | {d['critical_flip']} |")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golden", type=Path, default=GOLDEN_SET)
    ap.add_argument("--relabel", type=Path, default=MSA_RELABEL)
    ap.add_argument("--out-dir", type=Path, default=EVALS)
    args = ap.parse_args()
    golden, relabel = read_jsonl(args.golden), read_jsonl(args.relabel)
    if not golden or not relabel:
        print(f"Need both {args.golden} and {args.relabel} with human labels. "
              "Run: python src/label_tool.py, then python src/label_tool.py --msa", file=sys.stderr)
        return 2
    m = compute(golden, relabel)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "msa_report.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    md = report_md(m)
    (args.out_dir / "msa_report.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
