"""Interactive terminal labeler for the human Golden Set (PowerShell-friendly).

    python src/label_tool.py                 # label data/processed/labeling_queue.jsonl
                                             #   -> evals/golden_set.jsonl (auto-resume)
    python src/label_tool.py --msa           # blind 40-row re-label (no ODINO, no prior labels)
                                             #   -> evals/msa_relabel.jsonl
    python src/label_tool.py --labeler "SK"  # record who labeled (default: $LABELER or 'human')

Keys at the severity prompt:  1=P1_CRITICAL  2=P2_HIGH  3=P3_MODERATE  4=P4_LOW
                              u=undo last saved label   q=save & quit
Keys at the category prompt:  f c p e s o   (b=back to severity, q=quit without saving this one)
Then an optional one-line note (Enter to skip).

Each label is appended and fsync'd as soon as it is entered, so quitting or a crash loses
nothing. Rubric: evals/labeling_rubric.md.

Human-only guard: the default outputs (evals/golden_set.jsonl, evals/msa_relabel.jsonl) are
written only from an interactive console. Piped or scripted input is refused, so labels
cannot be auto-generated.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CATEGORIES, GOLDEN_SET, LABELING_QUEUE, MSA_QUEUE, MSA_RELABEL,  # noqa: E402
                    RUBRIC_VERSION, SEVERITIES, hidden_hazard)

SEV_KEYS = {"1": "P1_CRITICAL", "2": "P2_HIGH", "3": "P3_MODERATE", "4": "P4_LOW"}
CAT_KEYS = {k.lower(): k for k in CATEGORIES}


# ------------------------------------------------------------------------ file io
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def undo_last(path: Path) -> dict | None:
    """Remove the last record (atomic rewrite). Returns the removed record."""
    recs = read_jsonl(path)
    if not recs:
        return None
    last = recs.pop()
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)
    return last


# ------------------------------------------------------------------------ logic
def item_key(item: dict, msa: bool) -> str:
    return item["msa_id"] if msa else item["odino"]


def pending(queue: list[dict], done: list[dict], msa: bool) -> list[dict]:
    seen = {r["msa_id"] if msa else r["odino"] for r in done}
    return [q for q in queue if item_key(q, msa) not in seen]


def build_record(item: dict, severity: str, category: str, note: str, labeler: str, msa: bool) -> dict:
    assert severity in SEVERITIES, severity
    assert category in CATEGORIES, category
    rec = {
        "odino": item["odino"],
        "vehicle": item["vehicle"],
        "severity": severity,
        "category": category,
        "category_name": CATEGORIES[category],
        "hidden_hazard": hidden_hazard(severity, item["crash"], item["fire"], item["injured"], item["deaths"]),
        "crash": item["crash"], "fire": item["fire"],
        "injured": int(item["injured"]), "deaths": int(item["deaths"]),
        "note": note.strip(),
        "labeler": labeler,
        "labeled_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rubric_version": RUBRIC_VERSION,
        "source": "human:label_tool.py",
    }
    if msa:
        rec = {"msa_id": item["msa_id"], **rec}
    return rec


def render(item: dict, pos: int, total: int, msa: bool) -> str:
    width = max(60, min(shutil.get_terminal_size((100, 30)).columns, 120)) - 2
    ident = f"MSA item {item['msa_id']}" if msa else f"ODINO {item['odino']}"
    flags = (f"CRASH={item['crash']}  FIRE={item['fire']}  INJURED={item['injured']}  "
             f"DEATHS={item['deaths']}  MILES={item.get('miles') or '-'}  SPEED={item.get('veh_speed') or '-'}")
    comps = "\n".join(textwrap.wrap(" | ".join(item["compdesc_list"]), width, initial_indent="  ",
                                    subsequent_indent="  "))
    body = "\n".join(textwrap.wrap(" ".join((item.get("cdescr") or "(blank narrative)").split()), width,
                                   initial_indent="  ", subsequent_indent="  "))
    bar = "=" * width
    return (f"\n{bar}\n[{pos}/{total}]  {item['vehicle']}   {ident}\n{bar}\n"
            f"COMPONENTS:\n{comps}\nFLAGS: {flags}\nNARRATIVE:\n{body}\n{'-' * width}")


# ------------------------------------------------------------------------ input
def console_keys() -> Iterator[str]:
    """Yield single key presses (lower-case) from the console."""
    if os.name == "nt":
        import msvcrt
        while True:
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):     # arrow/function key prefix: swallow
                msvcrt.getwch()
                continue
            if ch == "\x03":
                raise KeyboardInterrupt
            yield ch.lower()
    else:  # pragma: no cover - POSIX fallback
        import termios
        import tty
        fd = sys.stdin.fileno()
        while True:
            old = termios.tcgetattr(fd)
            try:
                tty.setraw(fd)
                ch = sys.stdin.read(1)
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
            if ch == "\x03":
                raise KeyboardInterrupt
            yield ch.lower()


def run(queue: list[dict], out_path: Path, *, msa: bool, labeler: str,
        keys: Iterator[str], read_note: Callable[[], str], echo: Callable[[str], None] = print) -> int:
    """Main loop. Returns the number of labels saved this session."""
    total = len(queue)
    saved = 0
    sev_menu = "Severity  [1]P1_CRITICAL [2]P2_HIGH [3]P3_MODERATE [4]P4_LOW   [u]ndo  [q]uit > "
    cat_menu = "Category  " + " ".join(f"[{k.lower()}]{v.split(' /')[0]}" for k, v in CATEGORIES.items()) + \
               "   [b]ack  [q]uit > "
    while True:
        done = read_jsonl(out_path)
        todo = pending(queue, done, msa)
        if not todo:
            echo(f"\nAll {total} items labeled -> {out_path}")
            return saved
        item = todo[0]
        echo(render(item, total - len(todo) + 1, total, msa))
        severity = category = None
        while category is None:
            echo(sev_menu)
            k = next(keys)
            if k == "q":
                echo(f"Saved. {len(done)}/{total} labeled -> {out_path}")
                return saved
            if k == "u":
                last = undo_last(out_path)
                echo("Nothing to undo." if last is None else
                     f"Undid {last.get('msa_id') or last['odino']} ({last['severity']}, {last['category']}).")
                if last is not None:
                    saved = max(0, saved - 1)
                    break
                continue
            if k not in SEV_KEYS:
                echo(f"  '{k}' is not a severity key")
                continue
            severity = SEV_KEYS[k]
            echo(f"  -> {severity}")
            while True:
                echo(cat_menu)
                c = next(keys)
                if c == "q":
                    echo(f"Saved. {len(done)}/{total} labeled (current item not saved) -> {out_path}")
                    return saved
                if c == "b":
                    severity = None
                    break
                if c in CAT_KEYS:
                    category = CAT_KEYS[c]
                    echo(f"  -> {category} = {CATEGORIES[category]}")
                    break
                echo(f"  '{c}' is not a category key")
        if category is None:      # undo or back: re-render the (new) next item
            continue
        note = read_note()
        rec = build_record(item, severity, category, note, labeler, msa)
        append_jsonl(out_path, rec)
        saved += 1
        hh = "  [HIDDEN HAZARD: critical with no structured flag]" if rec["hidden_hazard"] else ""
        echo(f"  saved {severity} / {category}{hh}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--msa", action="store_true", help="blind MSA re-label of msa_queue.jsonl")
    ap.add_argument("--queue", type=Path, help="override queue path")
    ap.add_argument("--out", type=Path, help="override output path (tests only)")
    ap.add_argument("--labeler", default=os.environ.get("LABELER", "human"))
    args = ap.parse_args()

    queue_path = args.queue or (MSA_QUEUE if args.msa else LABELING_QUEUE)
    out_path = args.out or (MSA_RELABEL if args.msa else GOLDEN_SET)
    protected = {GOLDEN_SET.resolve(), MSA_RELABEL.resolve()}
    if out_path.resolve() in protected and not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("Refusing to write the human Golden Set / MSA file from non-interactive input. "
              "Labels must be entered by a person at a console.", file=sys.stderr)
        return 2
    queue = read_jsonl(queue_path)
    if not queue:
        print(f"Queue is empty or missing: {queue_path}. Run: python src/prepare_sample.py", file=sys.stderr)
        return 1

    if args.msa:
        golden = {r["odino"] for r in read_jsonl(GOLDEN_SET)}
        missing = [q["msa_id"] for q in queue if q["odino"] not in golden]
        if missing:
            print(f"MSA re-label needs the original labels first: {len(missing)} of {len(queue)} MSA items "
                  "are not yet in evals/golden_set.jsonl. Finish Mode 1, then wait a few days "
                  "before running --msa.", file=sys.stderr)
            return 1
        # Blind: show only the MSA item, never the original label or ODINO.
        queue = [{k: v for k, v in q.items() if k not in ("stratum", "keyword_hits")} for q in queue]

    done = len(read_jsonl(out_path))
    print(f"{'MSA blind re-label' if args.msa else 'Golden Set labeling'}: {done}/{len(queue)} done. "
          f"Rubric: evals/labeling_rubric.md (v{RUBRIC_VERSION}). Writing to {out_path}")
    try:
        run(queue, out_path, msa=args.msa, labeler=args.labeler, keys=console_keys(),
            read_note=lambda: input("Note (Enter to skip) > "))
    except (KeyboardInterrupt, EOFError):
        print(f"\nInterrupted. Every completed label is already saved in {out_path}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
