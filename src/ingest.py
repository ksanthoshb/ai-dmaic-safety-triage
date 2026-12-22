"""Day 1 ingest: download NHTSA complaints + recalls, parse schemas dynamically, save Parquet.

Hard rules (CLAUDE.md / .claude/rules/data-hygiene.md):
  * Column names and counts come ONLY from CMPL.txt / RCL.txt; every TSV row must have
    exactly that many fields or the run fails.
  * Complaints are deduplicated on ODINO (multi-component rows aggregated; COMPDESC list kept).
  * Raw (pre-dedup) complaints are saved too, for audit.

Usage:
    python src/ingest.py            # skip downloads that already exist
    python src/ingest.py --force    # re-download everything
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import requests

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
PROCESSED = REPO / "data" / "processed"
TMP = REPO / ".tmp"
MANIFEST = RAW / "download_manifest.json"

SOURCES = {
    "CMPL.txt": "https://static.nhtsa.gov/odi/ffdd/cmpl/CMPL.txt",
    "FLAT_CMPL.zip": "https://static.nhtsa.gov/odi/ffdd/cmpl/FLAT_CMPL.zip",
    "RCL.txt": "https://static.nhtsa.gov/odi/ffdd/rcl/RCL.txt",
    "FLAT_RCL_POST_2010.zip": "https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_POST_2010.zip",
}

# Matches a field row in the FIELDS section of CMPL.txt / RCL.txt, for example
#   "1       CMPLID            CHAR(9)       NHTSA'S INTERNAL ..."
#   "40     RESTRAINT_TYPE     CHAR(4) ..."            (narrower spacing)
#   "28\t\t DO_NOT_DRIVE\t\t CHAR(3)\t ..."            (tabs, RCL.txt May 2025)
# Continuation lines of descriptions start with whitespace and no field number, so
# they never match.
FIELD_RE = re.compile(r"^\s*(\d+)\s+([A-Z][A-Z0-9_]*)\s+((?:CHAR|NUMBER|DATE)\s*\(\s*\d+\s*\))")


def keep_temp_local() -> None:
    """Keep temp/cache files in the repo's .tmp/ (D:), never C:."""
    TMP.mkdir(parents=True, exist_ok=True)
    for var in ("TEMP", "TMP", "TMPDIR"):
        os.environ[var] = str(TMP)


# --------------------------------------------------------------------------- download
def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}


def download(name: str, url: str, force: bool, manifest: dict) -> None:
    dest = RAW / name
    if dest.exists() and not force:
        entry = manifest.get(name)
        if entry is None:
            mtime = datetime.fromtimestamp(dest.stat().st_mtime, tz=timezone.utc)
            manifest[name] = {
                "url": url,
                "downloaded_at_utc": None,
                "note": f"pre-existing file, not downloaded by ingest.py; file mtime {mtime.isoformat()}",
                "bytes": dest.stat().st_size,
            }
        print(f"  skip  {name} (exists; pass --force to re-download)")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"  GET   {url}")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(part, "wb") as fh:
            for chunk in r.iter_content(chunk_size=8 << 20):
                fh.write(chunk)
        last_modified = r.headers.get("Last-Modified")
    part.replace(dest)
    manifest[name] = {
        "url": url,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "server_last_modified": last_modified,
        "bytes": dest.stat().st_size,
    }


# ------------------------------------------------------------------- schema parsing
def parse_dictionary(path: Path) -> list[str]:
    """Return ordered field names from an NHTSA data-dictionary text file."""
    text = path.read_text(encoding="utf-8", errors="strict")
    marker = re.search(r"^FIELDS:\s*$", text, flags=re.MULTILINE)
    if not marker:
        raise ValueError(f"{path.name}: no 'FIELDS:' section found; layout changed?")
    fields: list[tuple[int, str, str]] = []
    for line in text[marker.end():].splitlines():
        m = FIELD_RE.match(line)
        if m:
            fields.append((int(m.group(1)), m.group(2), m.group(3)))
    nums = [f[0] for f in fields]
    names = [f[1] for f in fields]
    assert nums == list(range(1, len(nums) + 1)), f"{path.name}: field numbers not 1..N contiguous: {nums}"
    assert len(set(names)) == len(names), f"{path.name}: duplicate field names {names}"
    print(f"\n{path.name}: parsed {len(names)} fields")
    for n, name, typ in fields:
        print(f"  {n:>2}  {name:<20} {typ}")
    return names


# ----------------------------------------------------------------------- TSV -> parquet
def zip_member(zpath: Path) -> zipfile.ZipInfo:
    with zipfile.ZipFile(zpath) as z:
        members = [i for i in z.infolist() if not i.is_dir()]
    assert len(members) == 1, f"{zpath.name}: expected 1 member, found {[m.filename for m in members]}"
    return members[0]


def count_lines(zpath: Path, member: str) -> int:
    n = 0
    with zipfile.ZipFile(zpath) as z, z.open(member) as fh:
        while chunk := fh.read(64 << 20):
            n += chunk.count(b"\n")
    return n


def tsv_zip_to_parquet(zpath: Path, names: list[str], out: Path) -> int:
    """Stream the single TSV inside zpath to Parquet (all columns as strings).

    Every row must have exactly len(names) fields: rows that don't are counted by
    the invalid-row handler and the run then fails.
    """
    member = zip_member(zpath)
    bad: list[str] = []

    def on_invalid(row):  # pyarrow.csv.InvalidRow
        bad.append(f"line~{row.number}: expected {row.expected_columns}, got {row.actual_columns}")
        return "skip"

    read_opts = pacsv.ReadOptions(column_names=names, block_size=64 << 20, encoding="utf8")
    parse_opts = pacsv.ParseOptions(
        delimiter="\t", quote_char=False, double_quote=False, escape_char=False,
        newlines_in_values=False, invalid_row_handler=on_invalid,
    )
    conv_opts = pacsv.ConvertOptions(
        column_types={n: pa.string() for n in names}, strings_can_be_null=False,
        quoted_strings_can_be_null=False,
    )
    rows = 0
    with zipfile.ZipFile(zpath) as z, z.open(member.filename) as fh:
        reader = pacsv.open_csv(fh, read_options=read_opts, parse_options=parse_opts, convert_options=conv_opts)
        writer = None
        for batch in reader:
            if writer is None:
                writer = pq.ParquetWriter(out, batch.schema, compression="zstd")
            writer.write_batch(batch)
            rows += batch.num_rows
        if writer is not None:
            writer.close()
    lines = count_lines(zpath, member.filename)
    print(f"  {member.filename}: {member.file_size:,} bytes uncompressed, {lines:,} lines, "
          f"{rows:,} rows parsed with exactly {len(names)} fields, {len(bad):,} malformed")
    if bad:
        out.unlink(missing_ok=True)
        raise AssertionError(f"{zpath.name}: {len(bad)} rows do not have {len(names)} fields, e.g. {bad[:5]}")
    assert rows == lines, f"{zpath.name}: parsed rows {rows:,} != physical lines {lines:,}"
    return rows


# ------------------------------------------------------------------------- dedup
def to_int(arr: pa.ChunkedArray) -> pa.ChunkedArray:
    """Digits-only strings -> int64; anything else -> null."""
    stripped = pc.utf8_trim_whitespace(arr)
    ok = pc.match_substring_regex(stripped, r"^\d+$")
    return pc.cast(pc.if_else(ok, stripped, pa.scalar(None, pa.string())), pa.int64())


def dedup_complaints(raw_path: Path, out: Path) -> tuple[int, int]:
    """One row per ODINO.

    * Scalar fields come from the first source row of each ODINO, in file order.
    * COMPDESC      -> the distinct components joined with " | " (in first-seen order)
    * COMPDESC_LIST -> list<string> of those components
    * CRASH / FIRE  -> 'Y' if any source row says 'Y', otherwise the first row's value
    * INJURED / DEATHS -> max over source rows (int64)
    * N_SOURCE_ROWS, N_DISTINCT_VEHICLES (MAKE|MODEL|YEAR combos sharing the ODINO,
      possible for complaints received before Dec 15, 2002, per CMPL.txt)
    Columns are written one at a time to keep memory low.
    """
    pf = pq.ParquetFile(raw_path)
    all_cols = pf.schema_arrow.names
    meta = pq.read_table(raw_path, columns=["ODINO", "COMPDESC", "CRASH", "FIRE", "INJURED",
                                            "DEATHS", "MAKETXT", "MODELTXT", "YEARTXT"])
    n_raw = meta.num_rows
    veh = pc.binary_join_element_wise(meta["MAKETXT"], meta["MODELTXT"], meta["YEARTXT"], "|")
    meta = pa.table({
        "ODINO": meta["ODINO"],
        "row": pa.array(np.arange(n_raw, dtype=np.int64)),
        "COMPDESC": meta["COMPDESC"],
        "crash_y": pc.cast(pc.equal(meta["CRASH"], "Y"), pa.int8()),
        "fire_y": pc.cast(pc.equal(meta["FIRE"], "Y"), pa.int8()),
        "INJURED": to_int(meta["INJURED"]),
        "DEATHS": to_int(meta["DEATHS"]),
        "veh": veh,
    })
    g = (meta.group_by("ODINO", use_threads=False)
             .aggregate([("row", "min"), ("row", "count"), ("COMPDESC", "distinct"),
                         ("crash_y", "max"), ("fire_y", "max"), ("INJURED", "max"),
                         ("DEATHS", "max"), ("veh", "count_distinct")])
             .sort_by("row_min"))
    del meta
    idx = g["row_min"]
    n_dedup = g.num_rows

    def any_y(flag_max, first_vals):
        return pc.if_else(pc.equal(flag_max, 1), pa.scalar("Y"), first_vals)

    out_cols: dict[str, pa.ChunkedArray] = {}
    for col in all_cols:
        if col == "COMPDESC":
            out_cols["COMPDESC"] = pc.binary_join(g["COMPDESC_distinct"], " | ")
            out_cols["COMPDESC_LIST"] = g["COMPDESC_distinct"]
            continue
        if col in ("INJURED", "DEATHS"):
            out_cols[col] = g[f"{col}_max"]
            continue
        first = pq.read_table(raw_path, columns=[col])[col].take(idx)
        if col == "CRASH":
            first = any_y(g["crash_y_max"], first)
        elif col == "FIRE":
            first = any_y(g["fire_y_max"], first)
        out_cols[col] = first
    out_cols["N_SOURCE_ROWS"] = g["row_count"]
    out_cols["N_DISTINCT_VEHICLES"] = g["veh_count_distinct"]
    table = pa.table(out_cols)
    assert table.num_rows == n_dedup
    assert pc.count_distinct(table["ODINO"]).as_py() == n_dedup, "ODINO not unique after dedup"
    pq.write_table(table, out, compression="zstd")
    multi = pc.sum(pc.greater(g["row_count"], 1)).as_py()
    multi_veh = pc.sum(pc.greater(g["veh_count_distinct"], 1)).as_py()
    print(f"  ODINOs with >1 source row: {multi:,}; ODINOs spanning >1 make|model|year: {multi_veh:,}")
    return n_raw, n_dedup


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="re-download files even if present")
    args = ap.parse_args()

    keep_temp_local()
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    run_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    print(f"== Download ({run_at} UTC run) ==")
    manifest = load_manifest()
    for name, url in SOURCES.items():
        download(name, url, args.force, manifest)
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for name in SOURCES:
        e = manifest[name]
        when = e.get("downloaded_at_utc") or e.get("note")
        print(f"  {name:<24} {e['bytes']:>15,} bytes ({e['bytes'] / 2**20:8.1f} MiB)  "
              f"downloaded: {when}  server Last-Modified: {e.get('server_last_modified')}")

    print("\n== Schemas (parsed from data dictionaries) ==")
    cmpl_cols = parse_dictionary(RAW / "CMPL.txt")
    rcl_cols = parse_dictionary(RAW / "RCL.txt")
    for req in ("ODINO", "COMPDESC", "CDESCR", "YEARTXT", "MAKETXT", "MODELTXT"):
        assert req in cmpl_cols, f"CMPL.txt missing expected field {req}"
    for req in ("DO_NOT_DRIVE", "PARK_OUTSIDE"):
        assert req in rcl_cols, f"RCL.txt missing {req} (May 2025 fields)"

    print("\n== Complaints TSV -> Parquet ==")
    raw_pq = PROCESSED / "complaints_raw.parquet"
    tsv_zip_to_parquet(RAW / "FLAT_CMPL.zip", cmpl_cols, raw_pq)
    print("\n== Complaints dedup on ODINO ==")
    dedup_pq = PROCESSED / "complaints_dedup.parquet"
    n_raw, n_dedup = dedup_complaints(raw_pq, dedup_pq)

    print("\n== Recalls TSV -> Parquet ==")
    rcl_pq = PROCESSED / "recalls_post_2010.parquet"
    n_rcl = tsv_zip_to_parquet(RAW / "FLAT_RCL_POST_2010.zip", rcl_cols, rcl_pq)
    rcl = pq.read_table(rcl_pq, columns=["CAMPNO", "DO_NOT_DRIVE", "PARK_OUTSIDE"])
    advisory = {}
    for col in ("DO_NOT_DRIVE", "PARK_OUTSIDE"):
        vc = {d["values"]: d["counts"] for d in pc.value_counts(rcl[col]).to_pylist()}
        advisory[col] = vc
        print(f"  {col} present: values (rows) {vc}")

    summary = {
        "run_at_utc": run_at,
        "downloads": manifest,
        "complaints_columns": cmpl_cols,
        "recalls_columns": rcl_cols,
        "complaints_raw_rows": n_raw,
        "complaints_dedup_odino_rows": n_dedup,
        "recalls_rows": n_rcl,
        "recalls_distinct_campno": pc.count_distinct(rcl["CAMPNO"]).as_py(),
        "recall_advisory_value_counts": advisory,
        "outputs": [str(p.relative_to(REPO)) for p in (raw_pq, dedup_pq, rcl_pq)],
    }
    (PROCESSED / "ingest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n== Summary ==")
    print(f"  Complaints raw rows:           {n_raw:,}")
    print(f"  Complaints dedup ODINO rows:   {n_dedup:,}")
    print(f"  Recall rows (post-2010):       {n_rcl:,}  ({summary['recalls_distinct_campno']:,} campaigns)")
    print(f"  DO_NOT_DRIVE / PARK_OUTSIDE in recalls schema: "
          f"{'DO_NOT_DRIVE' in rcl_cols} / {'PARK_OUTSIDE' in rcl_cols}")
    print(f"  Wrote: {', '.join(summary['outputs'])}, data/processed/ingest_summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
