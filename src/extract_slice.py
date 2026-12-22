"""Extract the approved 2021 Three-Vehicle Cohort into small Parquet files and profile it.

Inputs : data/processed/complaints_dedup.parquet, data/processed/recalls_post_2010.parquet
Outputs: data/processed/slice_complaints.parquet   (2,572 rows expected)
         data/processed/slice_recalls.parquet
         data/processed/slice_profile.json / slice_profile.md

The full Parquet files are scanned batch by batch with a pushed-down filter, so the
full complaint table is never held in memory (5.9 GB RAM machine).

Recall date: the RCL dictionary has no "RDATE" field. The profile reports RCDATE (Part 573
report received by NHTSA) and ODATE (owners notified).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import (COHORT, EXPECTED_TOTAL, PROCESSED, SLICE_COMPLAINTS, SLICE_RECALLS,  # noqa: E402
                    is_unflagged, keep_temp_local)

LAG_QUANTILES = [0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
MIN_PLAUSIBLE_DATE = pd.Timestamp("1949-01-01")
SUMMARY_CHARS = 220


def _norm(field: str):
    return pc.utf8_upper(pc.utf8_trim_whitespace(ds.field(field)))


def cohort_filter():
    expr = None
    for v in COHORT:
        e = (_norm("MAKETXT") == v["MAKETXT"]) & (_norm("MODELTXT") == v["MODELTXT"]) & \
            (_norm("YEARTXT") == v["YEARTXT"])
        expr = e if expr is None else expr | e
    return expr


def add_vehicle(t: pa.Table) -> pa.Table:
    vehicle = pc.binary_join_element_wise(
        pc.utf8_trim_whitespace(t["YEARTXT"]),
        pc.utf8_upper(pc.utf8_trim_whitespace(t["MAKETXT"])),
        pc.utf8_upper(pc.utf8_trim_whitespace(t["MODELTXT"])), " ")
    return t.append_column("VEHICLE", vehicle)


def variants(path, make_model_prefixes: list[tuple[str, str]]) -> pd.DataFrame:
    """Count 2021 MODELTXT values that start with an in-scope model name (scope transparency)."""
    t = ds.dataset(path).to_table(columns=["MAKETXT", "MODELTXT", "YEARTXT"],
                                  filter=_norm("YEARTXT") == "2021")
    df = t.to_pandas()
    for c in ("MAKETXT", "MODELTXT"):
        df[c] = df[c].str.strip().str.upper()
    mask = pd.Series(False, index=df.index)
    for mk, md in make_model_prefixes:
        mask |= df["MAKETXT"].eq(mk) & df["MODELTXT"].str.startswith(md)
    return df[mask].groupby(["MAKETXT", "MODELTXT"]).size().rename("rows").reset_index()


def system_of(comp: str) -> str:
    return comp.split(":")[0].strip().upper()


def brief(text: str) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= SUMMARY_CHARS else text[:SUMMARY_CHARS].rsplit(" ", 1)[0] + " ..."


def parse_date(s: pd.Series) -> pd.Series:
    raw = s.str.strip()
    d = pd.to_datetime(raw.where(~raw.isin(["", "0", "00000000"])), format="%Y%m%d", errors="coerce")
    return d.where((d >= MIN_PLAUSIBLE_DATE) & (d <= pd.Timestamp(datetime.now(timezone.utc).date())))


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append(f"{v:,.1f}")
            elif isinstance(v, (int,)) and not isinstance(v, bool):
                cells.append(f"{v:,}")
            else:
                cells.append(str(v).replace("|", "/"))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> int:
    keep_temp_local()
    run_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # ---- complaints slice
    cmpl = add_vehicle(ds.dataset(PROCESSED / "complaints_dedup.parquet").to_table(filter=cohort_filter()))
    pq.write_table(cmpl, SLICE_COMPLAINTS, compression="zstd")
    per_vehicle = {d["values"]: d["counts"] for d in pc.value_counts(cmpl["VEHICLE"]).to_pylist()}
    for v in COHORT:
        got = per_vehicle.get(v["vehicle"], 0)
        assert got == v["expected"], f"{v['vehicle']}: {got} complaints, Stage Gate 1 approved {v['expected']}"
    assert cmpl.num_rows == EXPECTED_TOTAL
    assert pc.count_distinct(cmpl["ODINO"]).as_py() == cmpl.num_rows, "ODINO not unique in slice"

    # ---- recalls slice
    rcl = add_vehicle(ds.dataset(PROCESSED / "recalls_post_2010.parquet").to_table(filter=cohort_filter()))
    pq.write_table(rcl, SLICE_RECALLS, compression="zstd")
    print(f"Wrote {SLICE_COMPLAINTS.name}: {cmpl.num_rows:,} rows; {SLICE_RECALLS.name}: {rcl.num_rows:,} rows")

    df = cmpl.drop_columns([c for c in cmpl.column_names if c not in (
        "ODINO", "VEHICLE", "CRASH", "FIRE", "INJURED", "DEATHS", "COMPDESC_LIST", "FAILDATE",
        "DATEA", "LDATE", "CDESCR")]).to_pandas()
    r = rcl.to_pandas()

    # ---- campaign list (one row per campaign x component)
    r["DND"] = r["DO_NOT_DRIVE"].str.strip().str.upper().eq("YES")
    r["PARK"] = r["PARK_OUTSIDE"].str.strip().str.upper().eq("YES")
    exploded = df[["ODINO", "VEHICLE", "COMPDESC_LIST", "LDATE"]].explode("COMPDESC_LIST")
    exploded["COMP"] = exploded["COMPDESC_LIST"].astype("str").str.strip().str.upper()
    exploded["SYSTEM"] = exploded["COMP"].map(system_of)
    # The flat file repeats a campaign x component once per manufacturer part number
    # (MFR_COMP_PTNO); collapse to one row per vehicle x CAMPNO x component.
    for c in ("CAMPNO", "COMPNAME", "RCL_CMPT_ID"):
        r[c] = r[c].str.strip()
    ckey = ["VEHICLE", "CAMPNO", "COMPNAME", "RCL_CMPT_ID"]
    n_parts = r.groupby(ckey)["MFR_COMP_PTNO"].nunique().rename("mfr_part_numbers")
    r_c = r.drop_duplicates(ckey).join(n_parts, on=ckey)
    campaigns = []
    for _, row in r_c.sort_values(["VEHICLE", "RCDATE", "CAMPNO"]).iterrows():
        comp = row["COMPNAME"].strip().upper()
        veh_cmpl = exploded[exploded["VEHICLE"] == row["VEHICLE"]]
        exact = veh_cmpl.loc[veh_cmpl["COMP"] == comp, "ODINO"].nunique()
        system = veh_cmpl.loc[veh_cmpl["SYSTEM"] == system_of(comp), "ODINO"].nunique()
        campaigns.append({
            "vehicle": row["VEHICLE"], "CAMPNO": row["CAMPNO"].strip(),
            "RCL_CMPT_ID": row["RCL_CMPT_ID"].strip(), "COMPNAME": comp,
            "RCDATE": row["RCDATE"].strip(), "ODATE": row["ODATE"].strip(),
            "DO_NOT_DRIVE": row["DO_NOT_DRIVE"].strip(), "PARK_OUTSIDE": row["PARK_OUTSIDE"].strip(),
            "POTAFF": row["POTAFF"].strip(), "mfr_part_numbers": int(row["mfr_part_numbers"]),
            "complaints_exact_component": int(exact),
            "complaints_same_system": int(system),
            "summary": brief(row["DESC_DEFECT"]),
            "consequence": brief(row["CONEQUENCE_DEFECT"]),
        })
    camp_df = pd.DataFrame(campaigns)

    # ---- advisory component check: exact-component complaints by received date vs RCDATE
    advisory = []
    for c in campaigns:
        if c["DO_NOT_DRIVE"].upper() != "YES" and c["PARK_OUTSIDE"].upper() != "YES":
            continue
        m = exploded[(exploded["VEHICLE"] == c["vehicle"]) & (exploded["COMP"] == c["COMPNAME"])]
        m = m.drop_duplicates("ODINO")
        before = int((m["LDATE"].str.strip() < c["RCDATE"]).sum())
        advisory.append({**{k: c[k] for k in ("vehicle", "CAMPNO", "COMPNAME", "DO_NOT_DRIVE",
                                               "PARK_OUTSIDE", "RCDATE")},
                         "complaints_exact_component": c["complaints_exact_component"],
                         "received_before_RCDATE": before,
                         "received_on_or_after_RCDATE": c["complaints_exact_component"] - before,
                         "complaints_same_system": c["complaints_same_system"]})
    adv_df = pd.DataFrame(advisory)

    # ---- top 15 COMPDESC
    top_comp = (exploded.groupby("COMP")["ODINO"].nunique().sort_values(ascending=False)
                .head(15).rename("complaints").reset_index().rename(columns={"COMP": "COMPDESC"}))
    top_comp["pct_of_slice"] = 100 * top_comp["complaints"] / len(df)

    # ---- lag (valid FAILDATE only, negatives excluded)
    fail, datea = parse_date(df["FAILDATE"]), parse_date(df["DATEA"])
    lag_all = (datea - fail).dt.days
    invalid_fail = int(fail.isna().sum())
    negative = int((lag_all < 0).sum())
    lag = lag_all[lag_all >= 0].dropna()
    lag_rows = []
    for veh, g in [("ALL", lag)] + [(v["vehicle"], lag[df.loc[lag.index, "VEHICLE"] == v["vehicle"]]) for v in COHORT]:
        lag_rows.append({"vehicle": veh, "n": int(len(g)),
                         **{f"p{int(q * 100):02d}": float(g.quantile(q)) for q in LAG_QUANTILES},
                         "mean": round(float(g.mean()), 1)})
    lag_df = pd.DataFrame(lag_rows)

    # ---- flags per vehicle
    df["unflagged"] = [is_unflagged(c, f, i, d) for c, f, i, d in
                       zip(df["CRASH"], df["FIRE"], df["INJURED"].fillna(0), df["DEATHS"].fillna(0))]
    df["blank_cdescr"] = df["CDESCR"].str.strip().eq("")
    flags = (df.assign(crash=df["CRASH"].eq("Y"), fire=df["FIRE"].eq("Y"),
                       injury=df["INJURED"].fillna(0) > 0, death=df["DEATHS"].fillna(0) > 0)
               .groupby("VEHICLE")
               .agg(complaints=("ODINO", "size"), crash_y=("crash", "sum"), fire_y=("fire", "sum"),
                    with_injury=("injury", "sum"), injured_persons=("INJURED", "sum"),
                    with_death=("death", "sum"), unflagged=("unflagged", "sum"),
                    blank_cdescr=("blank_cdescr", "sum"))
               .reset_index())
    tot = flags.drop(columns="VEHICLE").sum()
    flags = pd.concat([flags, pd.DataFrame([{"VEHICLE": "ALL", **tot.to_dict()}])], ignore_index=True)
    int_cols = [c for c in flags.columns if c != "VEHICLE"]
    flags[int_cols] = flags[int_cols].astype("int64")
    flags["unflagged_pct"] = 100 * flags["unflagged"] / flags["complaints"]
    flags = flags.rename(columns={"VEHICLE": "vehicle"})

    # ---- dedup side effects inside the slice (approved rules; first vehicle kept)
    fx = cmpl.select(["N_SOURCE_ROWS", "N_DISTINCT_VEHICLES"]).to_pandas()
    dedup_fx = {"odinos_with_multiple_source_rows": int((fx["N_SOURCE_ROWS"] > 1).sum()),
                "odinos_spanning_multiple_vehicles": int((fx["N_DISTINCT_VEHICLES"] > 1).sum())}

    # ---- out-of-scope adjacent variants (transparency only)
    prefixes = [(v["MAKETXT"], v["MODELTXT"]) for v in COHORT]
    var_c = variants(PROCESSED / "complaints_dedup.parquet", prefixes)
    var_r = variants(PROCESSED / "recalls_post_2010.parquet", prefixes)
    var = var_c.merge(var_r, on=["MAKETXT", "MODELTXT"], how="outer", suffixes=("_complaints", "_recall_rows"))
    var = var.fillna(0)
    var[["rows_complaints", "rows_recall_rows"]] = var[["rows_complaints", "rows_recall_rows"]].astype("int64")
    var["in_scope"] = [any(mk == v["MAKETXT"] and md == v["MODELTXT"] for v in COHORT)
                       for mk, md in zip(var["MAKETXT"], var["MODELTXT"])]
    var = var.rename(columns={"rows_complaints": "complaints_2021", "rows_recall_rows": "recall_rows_2021"})

    # ---- save
    profile = {
        "generated_at_utc": run_at,
        "slice_rows": int(len(df)),
        "slice_recall_rows": int(len(r)),
        "slice_recall_campaigns": int(r["CAMPNO"].nunique()),
        "slice_recall_vehicle_campaign_components": int(len(r_c)),
        "flags_by_vehicle": flags.to_dict(orient="records"),
        "unflagged_total": int(df["unflagged"].sum()),
        "dedup_side_effects": dedup_fx,
        "ldate_range": [df["LDATE"].str.strip().min(), df["LDATE"].str.strip().max()],
        "recall_campaigns": campaigns,
        "advisory_component_check": advisory,
        "top15_compdesc": top_comp.to_dict(orient="records"),
        "lag_datea_minus_faildate_days": {
            "excluded_invalid_or_blank_faildate": invalid_fail,
            "excluded_negative_lag": negative,
            "by_vehicle": lag_rows,
        },
        "adjacent_variants_2021": var.to_dict(orient="records"),
    }
    (PROCESSED / "slice_profile.json").write_text(json.dumps(profile, indent=2, default=str), encoding="utf-8")

    camp_md = camp_df[["vehicle", "CAMPNO", "RCL_CMPT_ID", "COMPNAME", "RCDATE", "DO_NOT_DRIVE",
                       "PARK_OUTSIDE", "mfr_part_numbers", "complaints_exact_component", "complaints_same_system",
                       "summary"]]
    L = [
        "# Slice Profile: 2021 Three-Vehicle Cohort",
        "",
        f"_Generated {run_at} by `src/extract_slice.py` from `complaints_dedup.parquet` and "
        "`recalls_post_2010.parquet`. Exact match on MAKETXT/MODELTXT/YEARTXT (upper-cased, trimmed)._",
        "",
        f"- Slice complaints (unique ODINO): **{len(df):,}**",
        f"- Recall rows for the 3 vehicles: **{len(r):,}** (one row per manufacturer part number), "
        f"collapsing to **{len(r_c):,}** vehicle x campaign x component rows and **{r['CAMPNO'].nunique():,}** distinct campaigns",
        f"- Unflagged complaints (CRASH!=Y, FIRE!=Y, INJURED==0, DEATHS==0): "
        f"**{int(df['unflagged'].sum()):,}** ({100 * df['unflagged'].mean():.1f}%)",
        f"- Complaint received dates (LDATE): {profile['ldate_range'][0]} to {profile['ldate_range'][1]}",
        f"- Dedup side effects in slice: {dedup_fx['odinos_with_multiple_source_rows']:,} ODINOs had more than one "
        f"source row; {dedup_fx['odinos_spanning_multiple_vehicles']:,} span more than one vehicle (first vehicle kept)",
        "",
        "## 1. Structured flags by vehicle",
        "",
        md_table(flags),
        "",
        "## 2. Advisory recalls (DO_NOT_DRIVE or PARK_OUTSIDE = Yes): do slice complaints match the component?",
        "",
        "- **complaints_exact_component**: slice complaints for that vehicle with a COMPDESC that "
        "exactly equals the recall's COMPNAME.",
        "- **complaints_same_system**: complaints that share only the top-level system, the text "
        "before the first `:`.",
        "- **Before/after**: compares the complaint's LDATE with the recall's RCDATE.",
        "",
        md_table(adv_df) if len(adv_df) else "_No advisory campaigns._",
        "",
        "## 3. Exact recall campaign list (one row per campaign x component)",
        "",
        "RCDATE is the date NHTSA received the Part 573 report. The dictionary has no `RDATE` "
        "field. Each summary is the first ~220 characters of DESC_DEFECT.",
        "",
        md_table(camp_md),
        "",
        "## 4. Top 15 COMPDESC values (a complaint counts once per component it lists)",
        "",
        md_table(top_comp),
        "",
        "## 5. Reporting lag: DATEA - FAILDATE (days)",
        "",
        f"Excluded: {invalid_fail:,} complaints with a blank, invalid or implausible FAILDATE, and "
        f"{negative:,} with a negative lag.",
        "",
        md_table(lag_df),
        "",
        "## 6. Scope transparency: 2021 model-name variants (only exact names are in scope)",
        "",
        md_table(var),
        "",
    ]
    (PROCESSED / "slice_profile.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
