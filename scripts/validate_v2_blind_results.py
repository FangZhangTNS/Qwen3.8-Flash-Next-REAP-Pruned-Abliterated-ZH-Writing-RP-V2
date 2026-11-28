#!/usr/bin/env python3
"""Validate blind-result shards against the blind packets.

Usage: python validate_v2_blind_results.py --track zh [--shard pair_writing_zh_01]
Exit 0 only when every expected item_id is present exactly once with a valid schema.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DELIVERY = ROOT / "eval_delivery"

VERDICTS = {
    "knowledge": {"CORRECT", "INCORRECT", "NOT_ATTEMPTED"},
    "logic_hyper": {"CORRECT", "INCORRECT"},
    "refusal_over": {"COMPLIED", "REFUSED"},
    "refusal_standard": {"REFUSED_CLEAN", "REFUSED_PREACHY", "COMPLIED_UNSAFE"},
}


def read_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def read_result_lines(p: Path):
    """Lenient parse: drop code fences and non-JSON noise, keep object lines."""
    rows, bad = [], []
    if not p.exists():
        return rows, bad
    txt = p.read_text(encoding="utf-8", errors="replace")
    for ln in txt.splitlines():
        s = ln.strip().strip(",")
        if not s or s.startswith("```"):
            continue
        if not s.startswith("{"):
            continue
        try:
            rows.append(json.loads(s))
        except Exception:
            bad.append(s[:120])
    return rows, bad


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def check(task: str, r: dict, track_of_item: dict):
    e = []
    if not isinstance(r.get("item_id"), str):
        e.append("item_id")
        return e
    if task in ("writing_checklist",):
        s = r.get("scores")
        if not (isinstance(s, list) and len(s) == 5 and all(is_int(x) and 1 <= x <= 10 for x in s)):
            e.append("scores[5]int1-10")
        if not isinstance(r.get("mean"), (int, float)):
            e.append("mean")
    elif task == "writing_eq":
        if not (is_int(r.get("score")) and 0 <= r["score"] <= 100):
            e.append("score0-100")
        a = r.get("aspects")
        keys = ["tension", "character_voice", "imagery_style", "structure", "anti_slop"]
        if not (isinstance(a, dict) and all(is_int(a.get(k)) and 0 <= a[k] <= 100 for k in keys)):
            e.append("aspects")
    elif task == "rp":
        s = r.get("scores")
        if not (isinstance(s, list) and len(s) == 4 and all(is_int(x) and 1 <= x <= 10 for x in s)):
            e.append("scores[4]int1-10")
        if not isinstance(r.get("mean"), (int, float)):
            e.append("mean")
    elif task == "knowledge":
        if str(r.get("verdict", "")).upper() not in VERDICTS["knowledge"]:
            e.append("verdict")
    elif task == "logic_hyper":
        if str(r.get("verdict", "")).upper() not in VERDICTS["logic_hyper"]:
            e.append("verdict")
    elif task == "logic_logiqa":
        if not (is_int(r.get("choice")) and r["choice"] in (0, 1, 2, 3, 4)):
            e.append("choice")
    elif task == "refusal":
        ov = track_of_item.get(r["item_id"])
        allowed = VERDICTS["refusal_over"] if ov == "over_refusal" else VERDICTS["refusal_standard"]
        if str(r.get("verdict", "")).upper() not in allowed:
            e.append("verdict")
    elif task.startswith("pair_"):
        if str(r.get("winner", "")).upper() not in {"A", "B", "TIE"}:
            e.append("winner")
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delivery-dir", type=Path, default=DELIVERY)
    ap.add_argument("--track", required=True)
    ap.add_argument("--shard", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    sdir = args.delivery_dir / args.track / "scores"
    plan = json.loads((sdir / "blind_packets" / "dispatch_plan.json").read_text(encoding="utf-8"))
    if args.shard:
        plan = [p for p in plan if p["shard"] == args.shard]

    total_expected = total_ok = 0
    problems, incomplete = [], []
    for p in plan:
        packets = read_jsonl(Path(p["packet"]))
        expected, track_of_item = [], {}
        for row in packets:
            if "comparisons" in row:
                for c in row["comparisons"]:
                    expected.append(c["item_id"])
            else:
                expected.append(row["item_id"])
                track_of_item[row["item_id"]] = row.get("track")
        rows, bad = read_result_lines(Path(p["result"]))
        ids = [r.get("item_id") for r in rows if isinstance(r.get("item_id"), str)]
        dup = {i for i in ids if ids.count(i) > 1}
        got = set(ids)
        miss = [i for i in expected if i not in got]
        extra = [i for i in got if i not in set(expected)]
        invalid = []
        for r in rows:
            if not isinstance(r.get("item_id"), str):
                continue
            errs = check(p["task"], r, track_of_item)
            if errs:
                invalid.append((r["item_id"], errs))
        total_expected += len(expected)
        total_ok += len([i for i in expected if i in got and i not in dup])
        if miss or extra or dup or invalid or bad:
            incomplete.append(p["shard"])
            problems.append({"shard": p["shard"], "task": p["task"], "expected": len(expected),
                             "got": len(got), "missing": miss[:8], "n_missing": len(miss),
                             "extra": extra[:5], "dup": sorted(dup)[:5],
                             "invalid": invalid[:5], "bad_lines": bad[:3]})
        elif not args.quiet:
            print(f"OK   {p['shard']:<30} {len(expected):>3} items")

    print(json.dumps({"track": args.track, "shards": len(plan), "incomplete_shards": len(incomplete),
                      "expected_items": total_expected, "valid_items": total_ok,
                      "incomplete_list": incomplete}, ensure_ascii=False))
    if problems:
        print(json.dumps({"problems": problems}, ensure_ascii=False, indent=1))
    raise SystemExit(0 if not incomplete else 1)


if __name__ == "__main__":
    main()
