"""Day 1 data audit of the deduplicated NHTSA complaints (+ linkage to post-2010 recalls).

Inputs  (from src/ingest.py): data/processed/complaints_dedup.parquet,
                              data/processed/recalls_post_2010.parquet,
                              data/raw/download_manifest.json
Outputs: data/processed/audit_summary.json, data/processed/audit_summary.md

Recall linkage definitions (exact match after upper-case + whitespace trim):
  * vehicle link    : complaint (MAKETXT, MODELTXT, YEARTXT) appears in >=1 post-2010
                      recall row (YEARTXT 9999 excluded on both sides)
  * component link  : vehicle link AND one of the complaint's COMPDESC components equals
                      a recall COMPNAME for that same vehicle
  * DND / PARK link : vehicle link to >=1 campaign with DO_NOT_DRIVE / PARK_OUTSIDE == 'Yes'
Linkage only shows that a recall exists for the same vehicle (and component). It does not
show that the complaint caused the recall or was resolved by it.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
PROCESSED = REPO / "data" / "processed"
RAW = REPO / "data" / "raw"
TMP = REPO / ".tmp"

SLICE_YEARS = (2018, 2026)
TOP_N_PAIRS = 15
TOP_N_SLICES = 25
MIN_PLAUSIBLE_DATE = pd.Timestamp("1949-01-01")
MULTI_PRODUCT_CUTOFF = "20021215"   # CMPL.txt: ODINO may span products if LDATE < Dec 15, 2002
QUANTILES = [0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]


def keep_temp_local() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    for var in ("TEMP", "TMP", "TMPDIR"):
        os.environ[var] = str(TMP)


def norm(s: pd.Series) -> pd.Series:
    return s.str.strip().str.upper()


def date_audit(s: pd.Series, today: pd.Timestamp) -> tuple[pd.Series, dict]:
    raw = s.str.strip()
    blank = raw.eq("") | raw.eq("0") | raw.eq("00000000")
    parsed = pd.to_datetime(raw.where(~blank), format="%Y%m%d", errors="coerce")
    unparseable = parsed.isna() & ~blank
    implausible = parsed.notna() & ((parsed < MIN_PLAUSIBLE_DATE) | (parsed > today))
    valid = parsed.where(~implausible)
    info = {
        "min_valid": None if valid.isna().all() else valid.min().strftime("%Y-%m-%d"),
        "max_valid": None if valid.isna().all() else valid.max().strftime("%Y-%m-%d"),
        "blank_or_zero": int(blank.sum()),
        "unparseable": int(unparseable.sum()),
        "implausible_before_1949_or_future": int(implausible.sum()),
        "valid": int(valid.notna().sum()),
    }
    return valid, info


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append(f"{v:,.1f}")
            elif isinstance(v, int):
                cells.append(f"{v:,}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    keep_temp_local()
    run_at = datetime.now(timezone.utc)
    today = pd.Timestamp(run_at.date())
    manifest = json.loads((RAW / "download_manifest.json").read_text(encoding="utf-8"))
    cmpl_pq = PROCESSED / "complaints_dedup.parquet"
    rcl_pq = PROCESSED / "recalls_post_2010.parquet"

    # ---- CDESCR blank % (Arrow only, so the 1+ GB text column never goes to pandas)
    cdescr = pq.read_table(cmpl_pq, columns=["CDESCR"])["CDESCR"]
    n_blank_cdescr = pc.sum(pc.equal(pc.utf8_length(pc.utf8_trim_whitespace(cdescr)), 0)).as_py()
    del cdescr

    cols = ["ODINO", "MAKETXT", "MODELTXT", "YEARTXT", "CRASH", "FIRE", "INJURED", "DEATHS",
            "FAILDATE", "DATEA", "LDATE", "PROD_TYPE", "COMPDESC_LIST", "N_SOURCE_ROWS",
            "N_DISTINCT_VEHICLES"]
    df = pq.read_table(cmpl_pq, columns=cols).to_pandas()
    n = len(df)
    assert df["ODINO"].is_unique, "complaints_dedup.parquet is not unique on ODINO"

    # ---- dates
    dates = {}
    parsed = {}
    for c in ("LDATE", "DATEA", "FAILDATE"):
        parsed[c], dates[c] = date_audit(df[c], today)
    lag = (parsed["DATEA"] - parsed["FAILDATE"]).dt.days.dropna()
    lag_info = {
        "n_pairs_both_valid": int(len(lag)),
        "n_negative_lag": int((lag < 0).sum()),
        "quantiles_days": {f"p{int(q * 100):02d}": float(lag.quantile(q)) for q in QUANTILES},
        "mean_days": float(lag.mean()),
    }

    # ---- model year
    year = df["YEARTXT"].str.strip()
    n_9999 = int(year.eq("9999").sum())
    year_num = pd.to_numeric(year.where(year.str.fullmatch(r"\d{4}") & year.ne("9999")), errors="coerce")
    n_year_other_invalid = int((~year.str.fullmatch(r"\d{4}")).sum())

    # ---- severity totals
    severity = {
        "CRASH_Y": int(df["CRASH"].eq("Y").sum()),
        "FIRE_Y": int(df["FIRE"].eq("Y").sum()),
        "INJURED_sum": int(df["INJURED"].fillna(0).sum()),
        "DEATHS_sum": int(df["DEATHS"].fillna(0).sum()),
        "complaints_with_injury": int((df["INJURED"].fillna(0) > 0).sum()),
        "complaints_with_death": int((df["DEATHS"].fillna(0) > 0).sum()),
        "INJURED_non_numeric_null": int(df["INJURED"].isna().sum()),
        "DEATHS_non_numeric_null": int(df["DEATHS"].isna().sum()),
    }

    # ---- ODINO dedup side-effects
    multi_veh = df["N_DISTINCT_VEHICLES"] > 1
    dedup_info = {
        "odino_rows": n,
        "odinos_with_multiple_source_rows": int((df["N_SOURCE_ROWS"] > 1).sum()),
        "odinos_spanning_multiple_vehicles": int(multi_veh.sum()),
        "of_which_ldate_before_2002_12_15": int((multi_veh & (df["LDATE"].str.strip() < MULTI_PRODUCT_CUTOFF)).sum()),
    }

    # ---- recall linkage
    rcl = pq.read_table(rcl_pq, columns=["CAMPNO", "MAKETXT", "MODELTXT", "YEARTXT", "COMPNAME",
                                          "DO_NOT_DRIVE", "PARK_OUTSIDE"]).to_pandas()
    for c in ("MAKETXT", "MODELTXT", "YEARTXT", "COMPNAME"):
        rcl[c] = norm(rcl[c])
    rcl = rcl[rcl["YEARTXT"].ne("9999")]
    rcl["DND"] = rcl["DO_NOT_DRIVE"].str.strip().str.upper().eq("YES")
    rcl["PARK"] = rcl["PARK_OUTSIDE"].str.strip().str.upper().eq("YES")
    vkey = ["MAKETXT", "MODELTXT", "YEARTXT"]
    veh_rcl = pd.concat({
        "recall_campaigns": rcl.groupby(vkey)["CAMPNO"].nunique(),
        "dnd_campaigns": rcl[rcl["DND"]].groupby(vkey)["CAMPNO"].nunique(),
        "park_campaigns": rcl[rcl["PARK"]].groupby(vkey)["CAMPNO"].nunique(),
    }, axis=1).fillna(0).astype("int64").reset_index()
    comp_rcl = rcl[vkey + ["COMPNAME"]].drop_duplicates()

    k = df[["ODINO"]].copy()
    for c in vkey:
        k[c] = norm(df[c])
    k = k.merge(veh_rcl, on=vkey, how="left")
    k[["recall_campaigns", "dnd_campaigns", "park_campaigns"]] = (
        k[["recall_campaigns", "dnd_campaigns", "park_campaigns"]].fillna(0).astype("int64"))
    exploded = (df[["ODINO", "COMPDESC_LIST"]].explode("COMPDESC_LIST")
                  .rename(columns={"COMPDESC_LIST": "COMPNAME"}))
    exploded["COMPNAME"] = norm(exploded["COMPNAME"].astype("str"))
    exploded = exploded.merge(k[["ODINO"] + vkey], on="ODINO")
    comp_linked = set(exploded.merge(comp_rcl, on=vkey + ["COMPNAME"])["ODINO"])
    k["component_link"] = k["ODINO"].isin(comp_linked)
    del exploded

    yr_ok = year_num.between(*SLICE_YEARS)
    def linkage(mask: pd.Series) -> dict:
        m = k[mask.values]
        tot = len(m)
        return {
            "complaints": tot,
            "vehicle_link": int((m["recall_campaigns"] > 0).sum()),
            "component_link": int(m["component_link"].sum()),
            "dnd_link": int((m["dnd_campaigns"] > 0).sum()),
            "park_outside_link": int((m["park_campaigns"] > 0).sum()),
        }
    link_info = {
        "all_complaints": linkage(pd.Series(True, index=df.index)),
        "model_year_2011_plus": linkage(year_num >= 2011),
        f"model_year_{SLICE_YEARS[0]}_{SLICE_YEARS[1]}": linkage(yr_ok),
        "recall_rows_used_excl_9999": int(len(rcl)),
        "recall_campaigns_with_DO_NOT_DRIVE": int(rcl.loc[rcl["DND"], "CAMPNO"].nunique()),
        "recall_campaigns_with_PARK_OUTSIDE": int(rcl.loc[rcl["PARK"], "CAMPNO"].nunique()),
    }

    # ---- top make+model pairs, model years 2018-2026
    sub = df[yr_ok.values].copy()
    sub["MAKETXT"] = norm(sub["MAKETXT"])
    sub["MODELTXT"] = norm(sub["MODELTXT"])
    sub["crash_b"] = sub["CRASH"].eq("Y")
    sub["fire_b"] = sub["FIRE"].eq("Y")
    top_pairs = (sub.groupby(["MAKETXT", "MODELTXT"], observed=True)
                    .agg(complaints=("ODINO", "size"),
                         crash_y=("crash_b", "sum"),
                         fire_y=("fire_b", "sum"))
                    .sort_values("complaints", ascending=False).head(TOP_N_PAIRS).reset_index())

    # ---- slice candidates: make + model + single model year
    sub = sub.join(k.set_index("ODINO")[["recall_campaigns", "dnd_campaigns", "park_campaigns",
                                          "component_link"]], on="ODINO")
    sub["YEARTXT"] = sub["YEARTXT"].str.strip()
    sub["inj"] = sub["INJURED"].fillna(0)
    sub["dth"] = sub["DEATHS"].fillna(0)
    slices = (sub.groupby(vkey, observed=True)
                 .agg(complaints=("ODINO", "size"),
                      crash_y=("crash_b", "sum"),
                      fire_y=("fire_b", "sum"),
                      injured=("inj", "sum"), deaths=("dth", "sum"),
                      component_linked=("component_link", "sum"),
                      recall_campaigns=("recall_campaigns", "first"),
                      dnd_campaigns=("dnd_campaigns", "first"),
                      park_outside_campaigns=("park_campaigns", "first"))
                 .reset_index())
    slices["crash_pct"] = 100 * slices["crash_y"] / slices["complaints"]
    slices["fire_pct"] = 100 * slices["fire_y"] / slices["complaints"]
    slices["component_linked_pct"] = 100 * slices["component_linked"] / slices["complaints"]
    int_cols = ["complaints", "crash_y", "fire_y", "injured", "deaths", "component_linked",
                "recall_campaigns", "dnd_campaigns", "park_outside_campaigns"]
    slices[int_cols] = slices[int_cols].astype("int64")
    order = ["MAKETXT", "MODELTXT", "YEARTXT", "complaints", "crash_y", "crash_pct", "fire_y",
             "fire_pct", "injured", "deaths", "recall_campaigns", "dnd_campaigns",
             "park_outside_campaigns", "component_linked", "component_linked_pct"]
    slices = slices[order].sort_values("complaints", ascending=False)
    top_slices = slices.head(TOP_N_SLICES)
    advisory_slices = slices[(slices["dnd_campaigns"] + slices["park_outside_campaigns"]) > 0].head(TOP_N_SLICES)
    slices.to_csv(PROCESSED / "slice_candidates.csv", index=False)

    # ---- assemble
    summary = {
        "generated_at_utc": run_at.isoformat(timespec="seconds"),
        "data_sources": {name: {"server_last_modified": e.get("server_last_modified"),
                                "downloaded_at_utc": e.get("downloaded_at_utc"),
                                "bytes": e.get("bytes")} for name, e in manifest.items()},
        "complaints_dedup_rows": n,
        "dedup": dedup_info,
        "dates": dates,
        "datea_minus_faildate_lag": lag_info,
        "model_year": {"YEARTXT_9999": n_9999, "YEARTXT_9999_pct": 100 * n_9999 / n,
                       "YEARTXT_not_4_digits": n_year_other_invalid},
        "cdescr_blank": {"count": int(n_blank_cdescr), "pct": 100 * n_blank_cdescr / n},
        "severity_totals": severity,
        "recall_linkage": link_info,
        "top_make_model_pairs_my_2018_2026": top_pairs.to_dict(orient="records"),
        "top_slices_make_model_year_2018_2026": top_slices.round(2).to_dict(orient="records"),
        "top_slices_with_dnd_or_park_outside": advisory_slices.round(2).to_dict(orient="records"),
    }
    (PROCESSED / "audit_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    # ---- markdown
    def pct(a, b):
        return f"{a:,} ({100 * a / b:.2f}%)"
    ds = summary["data_sources"]
    L = [
        "# Data Audit Summary: NHTSA Complaints (deduplicated on ODINO)",
        "",
        f"_Generated {summary['generated_at_utc']} by `src/data_audit.py`. "
        f"Complaints file server date: {ds['FLAT_CMPL.zip']['server_last_modified']}; "
        f"recalls file server date: {ds['FLAT_RCL_POST_2010.zip']['server_last_modified']}._",
        "",
        "## 1. Volume & dedup",
        "",
        md_table(pd.DataFrame([
            {"metric": "Complaint records after ODINO dedup", "value": f"{n:,}"},
            {"metric": "ODINOs that had >1 source row (multi-component)", "value": f"{dedup_info['odinos_with_multiple_source_rows']:,}"},
            {"metric": "ODINOs spanning >1 make/model/year (first row kept)", "value": f"{dedup_info['odinos_spanning_multiple_vehicles']:,}"},
            {"metric": "  of which LDATE before 2002-12-15", "value": f"{dedup_info['of_which_ldate_before_2002_12_15']:,}"},
        ])),
        "",
        "## 2. Date ranges & invalid dates",
        "",
        md_table(pd.DataFrame([{"field": c, **v} for c, v in dates.items()])),
        "",
        f"Valid dates must fall between {MIN_PLAUSIBLE_DATE.date()} and the run date. Blank values, values "
        "that won't parse, and values outside that range are flagged and excluded.",
        "",
        "## 3. Reporting lag: DATEA - FAILDATE (days)",
        "",
        md_table(pd.DataFrame([{**lag_info["quantiles_days"], "mean": round(lag_info["mean_days"], 1),
                                "n_pairs": lag_info["n_pairs_both_valid"],
                                "negative_lag": lag_info["n_negative_lag"]}])),
        "",
        "## 4. Data quality flags",
        "",
        md_table(pd.DataFrame([
            {"flag": "YEARTXT == '9999' (unknown/NA placeholder)", "count": pct(n_9999, n)},
            {"flag": "YEARTXT not 4 digits", "count": pct(n_year_other_invalid, n)},
            {"flag": "Blank CDESCR narrative", "count": pct(int(n_blank_cdescr), n)},
            {"flag": "INJURED non-numeric (null)", "count": f"{severity['INJURED_non_numeric_null']:,}"},
            {"flag": "DEATHS non-numeric (null)", "count": f"{severity['DEATHS_non_numeric_null']:,}"},
        ])),
        "",
        "## 5. Severity totals (all dedup complaints)",
        "",
        md_table(pd.DataFrame([
            {"measure": "CRASH = Y", "value": pct(severity["CRASH_Y"], n)},
            {"measure": "FIRE = Y", "value": pct(severity["FIRE_Y"], n)},
            {"measure": "INJURED (sum of persons)", "value": f"{severity['INJURED_sum']:,}"},
            {"measure": "Complaints with >=1 injury", "value": pct(severity["complaints_with_injury"], n)},
            {"measure": "DEATHS (sum of persons)", "value": f"{severity['DEATHS_sum']:,}"},
            {"measure": "Complaints with >=1 death", "value": pct(severity["complaints_with_death"], n)},
        ])),
        "",
        "## 6. Linkage to FLAT_RCL_POST_2010 recalls",
        "",
        "These are exact matches on make, model and model year after upper-casing and trimming. "
        "A component link also requires that a complaint's COMPDESC equals the recall's COMPNAME. "
        "Recalls before 2010 are not in this file, so older complaints link less often by construction.",
        "",
        md_table(pd.DataFrame([
            {"population": pop, "complaints": f"{v['complaints']:,}",
             "vehicle_link": pct(v["vehicle_link"], v["complaints"]),
             "component_link": pct(v["component_link"], v["complaints"]),
             "DO_NOT_DRIVE_link": pct(v["dnd_link"], v["complaints"]),
             "PARK_OUTSIDE_link": pct(v["park_outside_link"], v["complaints"])}
            for pop, v in link_info.items() if isinstance(v, dict)])),
        "",
        f"Post-2010 recall campaigns with DO_NOT_DRIVE = Yes: {link_info['recall_campaigns_with_DO_NOT_DRIVE']:,}; "
        f"with PARK_OUTSIDE = Yes: {link_info['recall_campaigns_with_PARK_OUTSIDE']:,}.",
        "",
        f"## 7. Top {TOP_N_PAIRS} MAKETXT + MODELTXT pairs (model years {SLICE_YEARS[0]}-{SLICE_YEARS[1]})",
        "",
        md_table(top_pairs),
        "",
        f"## 8. Slice candidates: top {TOP_N_SLICES} make/model/model-year by complaint volume ({SLICE_YEARS[0]}-{SLICE_YEARS[1]})",
        "",
        md_table(top_slices.round(1)),
        "",
        f"## 9. Slice candidates with >=1 DO_NOT_DRIVE or PARK_OUTSIDE campaign (top {TOP_N_SLICES} by volume)",
        "",
        md_table(advisory_slices.round(1)),
        "",
        "_Full slice table: `data/processed/slice_candidates.csv`. Machine-readable summary: "
        "`data/processed/audit_summary.json`._",
        "",
    ]
    (PROCESSED / "audit_summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
