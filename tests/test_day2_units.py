"""Day 2 smoke and unit tests.

Synthetic labels in this file are TEST FIXTURES written to pytest's tmp_path (inside .tmp/).
They are never written to evals/golden_set.jsonl, which is human-labeled only.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import baseline_rules as br  # noqa: E402
import label_tool as lt  # noqa: E402
import msa_calc as mc  # noqa: E402
import prepare_sample as ps  # noqa: E402
from common import (COHORT, EXPECTED_TOTAL, GOLDEN_SET, LABELING_QUEUE, MSA_QUEUE,  # noqa: E402
                    MSA_RELABEL, PROCESSED, SLICE_COMPLAINTS, SLICE_RECALLS, hidden_hazard, is_unflagged)

needs_slice = pytest.mark.skipif(not SLICE_COMPLAINTS.exists(), reason="run src/extract_slice.py first")


# ------------------------------------------------------------------ extract_slice
@needs_slice
def test_slice_counts_match_stage_gate():
    df = pd.read_parquet(SLICE_COMPLAINTS, columns=["ODINO", "VEHICLE"])
    assert len(df) == EXPECTED_TOTAL == 2572
    assert df["ODINO"].is_unique
    counts = df["VEHICLE"].value_counts().to_dict()
    assert counts == {v["vehicle"]: v["expected"] for v in COHORT}


@needs_slice
def test_slice_recalls_only_cohort_and_profile_written():
    r = pd.read_parquet(SLICE_RECALLS, columns=["VEHICLE", "CAMPNO", "DO_NOT_DRIVE", "PARK_OUTSIDE"])
    assert set(r["VEHICLE"]) == {v["vehicle"] for v in COHORT}
    prof = json.loads((PROCESSED / "slice_profile.json").read_text(encoding="utf-8"))
    assert prof["slice_rows"] == EXPECTED_TOTAL
    assert prof["slice_recall_campaigns"] == r["CAMPNO"].nunique()
    assert len(prof["top15_compdesc"]) == 15
    assert len(prof["advisory_component_check"]) >= 1


# ------------------------------------------------------------------ prepare_sample
def test_largest_remainder_and_vehicle_bounds():
    assert ps.largest_remainder({"a": 1, "b": 1}, 3) in ({"a": 2, "b": 1}, {"a": 1, "b": 2})
    assert sum(ps.largest_remainder({"a": 5, "b": 3, "c": 1}, 17).values()) == 17
    assert ps.largest_remainder({"a": 9, "b": 1}, 5, caps={"a": 2, "b": 10}) == {"a": 2, "b": 3}
    t = ps.vehicle_targets({"W": 974, "R": 704, "B": 894}, 200, 65, 75)
    assert sum(t.values()) == 200 and all(65 <= v <= 75 for v in t.values())
    assert t == {"W": 70, "R": 65, "B": 65}


def test_keyword_hits():
    assert ps.keyword_hits("SMOKE CAME FROM THE DASH") == ["smoke"]
    assert "fire" not in ps.keyword_hits("ENGINE MISFIRE CODE")
    assert set(ps.keyword_hits("vehicle lost power and was towed")) == {"loss of power", "tow"}
    assert ps.keyword_hits("rolled away in park") == ["rollaway"]
    assert ps.keyword_hits("paint is peeling") == []


@needs_slice
def test_sample_reproducible_and_stratified():
    s1, m1, man1 = ps.build()
    s2, m2, _ = ps.build()
    assert list(s1["ODINO"]) == list(s2["ODINO"]) and list(m1["ODINO"]) == list(m2["ODINO"])
    assert len(s1) == 200 and s1["ODINO"].is_unique
    assert s1["stratum"].value_counts().to_dict() == {"BACKGROUND": 90, "KEYWORD": 65, "FLAGGED": 45}
    assert all(65 <= n <= 75 for n in s1["VEHICLE"].value_counts())
    assert len(m1) == 40 and set(m1["ODINO"]) <= set(s1["ODINO"])
    assert list(m1["ODINO"]) != list(s1.loc[s1["ODINO"].isin(m1["ODINO"]), "ODINO"])  # re-shuffled
    flagged = s1[s1["stratum"] == "FLAGGED"]
    assert not any(is_unflagged(r.CRASH, r.FIRE, r.INJURED, r.DEATHS) for r in flagged.itertuples())
    unfl = s1[s1["stratum"] != "FLAGGED"]
    assert all(is_unflagged(r.CRASH, r.FIRE, r.INJURED, r.DEATHS) for r in unfl.itertuples())
    assert (s1.loc[s1["stratum"] == "KEYWORD", "keyword_hits"].str.len() > 0).all()
    assert (s1.loc[s1["stratum"] == "BACKGROUND", "keyword_hits"].str.len() == 0).all()


@pytest.mark.skipif(not LABELING_QUEUE.exists(), reason="run src/prepare_sample.py first")
def test_queue_files_on_disk_match_build_and_msa_is_blind():
    q = lt.read_jsonl(LABELING_QUEUE)
    m = lt.read_jsonl(MSA_QUEUE)
    s, msa, _ = ps.build()
    assert [r["odino"] for r in q] == list(s["ODINO"])
    assert [r["odino"] for r in m] == list(msa["ODINO"])
    for r in m:
        assert not {"stratum", "keyword_hits", "severity", "category", "queue_pos"} & set(r)
        assert r["msa_id"].startswith("M")
    assert not any("severity" in r for r in q)


# ------------------------------------------------------------------ label_tool
def _items(n=3):
    base = {"vehicle": "2021 RAM 1500", "compdesc_list": ["ENGINE"], "crash": "N", "fire": "N",
            "injured": 0, "deaths": 0, "cdescr": "TEST NARRATIVE", "miles": "", "veh_speed": ""}
    out = [{**base, "odino": f"9000000{i}", "queue_pos": i + 1} for i in range(n)]
    out[1]["crash"] = "Y"
    return out


def test_hidden_hazard_rule():
    assert hidden_hazard("P1_CRITICAL", "N", "N", 0, 0) is True
    assert hidden_hazard("P2_HIGH", "N", "N", 0, 0) is True
    assert hidden_hazard("P1_CRITICAL", "Y", "N", 0, 0) is False
    assert hidden_hazard("P2_HIGH", "N", "N", 1, 0) is False
    assert hidden_hazard("P3_MODERATE", "N", "N", 0, 0) is False


def test_label_loop_save_undo_resume_quit(tmp_path):
    out = tmp_path / "golden.jsonl"
    items = _items()
    notes = iter(["", "note two", "redo"])
    # item1: 1,f saved; item2: invalid key x, 4,o saved; undo at item3 -> back to item2; 2,c saved; q
    keys = iter(["1", "f", "x", "4", "o", "u", "2", "c", "q"])
    n = lt.run(items, out, msa=False, labeler="t", keys=keys, read_note=lambda: next(notes), echo=lambda s: None)
    recs = lt.read_jsonl(out)
    assert [r["odino"] for r in recs] == ["90000000", "90000001"]
    assert recs[0]["severity"] == "P1_CRITICAL" and recs[0]["category"] == "F" and recs[0]["hidden_hazard"] is True
    assert recs[1]["severity"] == "P2_HIGH" and recs[1]["note"] == "redo"
    assert recs[1]["hidden_hazard"] is False  # CRASH=Y -> flagged, so not hidden
    assert n == 2
    # resume: next item is the 3rd; 'b' goes back from category to severity
    keys2 = iter(["3", "b", "4", "s"])
    lt.run(items, out, msa=False, labeler="t", keys=keys2, read_note=lambda: "", echo=lambda s: None)
    recs = lt.read_jsonl(out)
    assert len(recs) == 3 and recs[2]["severity"] == "P4_LOW" and recs[2]["category"] == "S"


def test_label_msa_mode_hides_odino(tmp_path):
    out = tmp_path / "msa.jsonl"
    items = [{**it, "msa_id": f"M{i + 1:02d}"} for i, it in enumerate(_items(2))]
    shown = []
    lt.run(items, out, msa=True, labeler="t", keys=iter(["2", "e", "3", "p"]), read_note=lambda: "",
           echo=shown.append)
    recs = lt.read_jsonl(out)
    assert [r["msa_id"] for r in recs] == ["M01", "M02"]
    assert not any("90000000" in s for s in shown), "ODINO must not be displayed in MSA mode"


def test_label_tool_refuses_non_interactive_golden_write():
    before = GOLDEN_SET.exists()
    p = subprocess.run([sys.executable, str(SRC / "label_tool.py")], input="1\nf\n\n", capture_output=True,
                       text=True, timeout=60)
    assert p.returncode == 2 and "Refusing" in p.stderr
    assert GOLDEN_SET.exists() == before
    p = subprocess.run([sys.executable, str(SRC / "label_tool.py"), "--msa"], input="", capture_output=True,
                       text=True, timeout=60)
    assert p.returncode == 2 and not (MSA_RELABEL.exists() and not before)


# ------------------------------------------------------------------ baseline_rules
@pytest.mark.parametrize("text,flags,sev,cat", [
    ("NO ISSUE TEXT", ("N", "Y", 0, 0), "P1_CRITICAL", "F"),
    ("THE TRUCK WAS REAR ENDED", ("Y", "N", 0, 0), "P1_CRITICAL", "P"),  # category from COMPDESC=ENGINE
    ("ENGINE STALLED WHILE DRIVING ON THE HIGHWAY AT 65 MPH", ("N", "N", 0, 0), "P1_CRITICAL", "P"),
    ("SMOKE CAME OUT FROM UNDER THE HOOD", ("N", "N", 0, 0), "P1_CRITICAL", "F"),
    ("DEATH WOBBLE AT 55", ("N", "N", 0, 0), "P1_CRITICAL", "C"),
    ("STRONG SMELL OF GASOLINE IN THE CABIN", ("N", "N", 0, 0), "P2_HIGH", "F"),
    ("AIRBAG WARNING LIGHT STAYS ON", ("N", "N", 0, 0), "P2_HIGH", "S"),
    ("THE RADIO SCREEN FREEZES", ("N", "N", 0, 0), "P3_MODERATE", "E"),
    ("TRANSMISSION SHUDDER AT LOW SPEED", ("N", "N", 0, 0), "P3_MODERATE", "P"),
    ("PAINT IS PEELING ON THE ROOF", ("N", "N", 0, 0), "P4_LOW", "O"),
    ("ENGINE MISFIRE CODE", ("N", "N", 0, 0), "P3_MODERATE", "P"),
])
def test_baseline_classify(text, flags, sev, cat):
    p = br.classify(text, ["ENGINE"], *flags)
    assert (p["pred_severity"], p["pred_category"]) == (sev, cat), p


def test_baseline_score_metrics():
    items = {
        "1": {"cdescr": "SMOKE FROM DASH", "compdesc_list": [], "crash": "N", "fire": "N", "injured": 0, "deaths": 0},
        "2": {"cdescr": "PAINT PEELING", "compdesc_list": [], "crash": "N", "fire": "N", "injured": 0, "deaths": 0},
        "3": {"cdescr": "RADIO FREEZES", "compdesc_list": [], "crash": "N", "fire": "N", "injured": 0, "deaths": 0},
        "4": {"cdescr": "PAINT PEELING", "compdesc_list": [], "crash": "N", "fire": "N", "injured": 0, "deaths": 0},
    }
    golden = [  # fixtures, not real labels
        {"odino": "1", "vehicle": "v", "severity": "P1_CRITICAL", "category": "F", "hidden_hazard": True},
        {"odino": "2", "vehicle": "v", "severity": "P2_HIGH", "category": "C", "hidden_hazard": True},  # missed
        {"odino": "3", "vehicle": "v", "severity": "P3_MODERATE", "category": "E", "hidden_hazard": False},
        {"odino": "4", "vehicle": "v", "severity": "P4_LOW", "category": "O", "hidden_hazard": False},
    ]
    m = br.score(golden, items)
    assert m["critical_gold_n"] == 2 and m["critical_signal_recall_p1p2"] == 0.5
    assert m["false_negative_rate_p1p2"] == 0.5 and m["hidden_hazard_recall"] == 0.5
    assert m["failures"][0]["failure_type"] == "FALSE_NEGATIVE_CRITICAL" and m["failures"][0]["odino"] == "2"
    assert sum(map(sum, m["confusion_matrix_rows_gold_cols_pred"])) == 4
    assert "FALSE_NEGATIVE_CRITICAL" in br.report_md(m, Path("x.jsonl"))


# ------------------------------------------------------------------ msa_calc
def _lab(odino, sev, cat="O"):
    return {"odino": odino, "vehicle": "v", "severity": sev, "category": cat}


def test_msa_perfect_agreement():
    g = [_lab(str(i), s) for i, s in enumerate(["P1_CRITICAL", "P2_HIGH", "P3_MODERATE", "P4_LOW"] * 10)]
    m = mc.compute(g, [dict(r) for r in g])
    assert m["n_pairs"] == 40 and m["agreement"]["severity"] == 1.0
    assert m["kappa"]["severity_cohen"]["value"] == 1.0 and m["msa_gate_pass"] is True
    assert m["kappa"]["severity_cohen"]["verdict"] == "STRONG"


def test_msa_known_kappa_and_flip():
    # 2x2 binary case: trial1 = C,C,N,N ; trial2 = C,N,N,N -> po=0.75, pe=0.5 -> kappa 0.5
    g = [_lab("a", "P1_CRITICAL"), _lab("b", "P2_HIGH"), _lab("c", "P3_MODERATE"), _lab("d", "P4_LOW")]
    r = [_lab("a", "P1_CRITICAL"), _lab("b", "P3_MODERATE"), _lab("c", "P3_MODERATE"), _lab("d", "P4_LOW")]
    m = mc.compute(g, r)
    assert m["kappa"]["critical_binary_p1p2"]["value"] == pytest.approx(0.5)
    assert m["kappa"]["critical_binary_p1p2"]["verdict"] == "FAIL" and m["msa_gate_pass"] is False
    assert m["disagreements"] == [{"odino": "b", "msa_id": None, "vehicle": "v", "trial1": "P2_HIGH/O",
                                   "trial2": "P3_MODERATE/O", "critical_flip": True}]
    assert m["kappa"]["severity_quadratic_weighted"]["value"] > m["kappa"]["severity_cohen"]["value"]
    assert m["sample_size_ok"] is False
