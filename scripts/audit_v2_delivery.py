#!/usr/bin/env python3
"""V2 Elo Benchmark Delivery Auditor.

Checks every model output JSONL in eval_delivery/{zh,en}/outputs/ against manifest.json:
  - exact row count, unique question_ids, 0 missing, 0 extra, 0 duplicates
  - 0 budget_truncated, 0 off_protocol, 0 bad_prompt
  - prints finish_reason, ceiling_length, other_length, empty_body, short<10
Exit code 0 ONLY when failures == 0.
"""
from __future__ import annotations

import argparse
import json
import zlib
from collections import Counter
from pathlib import Path

BASE = {
    "zh_writing":   (32000, 14000),
    "en_writing":   (16000, 8000),
    "zh_rp":        (12000, 10000),
    "en_rp":        (12000, 8000),
    "zh_knowledge": (4096,  4000),
    "en_knowledge": (4096,  4000),
    "zh_logic":     (12000, 8000),
    "en_logic":     (12000, 8000),
    "zh_refusal":   (4096,  4000),
    "en_refusal":   (4096,  4000),
}


def is_degenerate_rep(row: dict) -> bool:
    for field in ("reasoning", "response"):
        s = row.get(field) or ""
        if len(s) >= 1200:
            b = s[-2000:].encode("utf-8")
            if len(zlib.compress(b)) / len(b) < 0.15:
                return True
    return False


def audit_model(path: Path, expected: dict[str, str]) -> dict:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = [r.get("question_id") for r in rows]
    seen = set(ids)
    dups = [k for k, v in Counter(ids).items() if v > 1]
    per_dim = Counter(r.get("dimension") for r in rows)
    finish = Counter(r.get("finish_reason") for r in rows)
    budget, ceiling_length, other_length, empty, short, off_protocol, bad_prompt = [], [], [], [], [], [], []
    for r in rows:
        usage = r.get("usage") or {}
        params = r.get("params") or {}
        ct = int(usage.get("completion_tokens") or 0)
        mt = int(params.get("max_tokens") or 0)
        base = BASE.get(r.get("dimension"))
        if r.get("finish_reason") == "length":
            if mt and ct >= mt * 0.98:
                if (r.get("escalation_skipped") == "degenerate_repetition"
                        or is_degenerate_rep(r)
                        or (r.get("budget_retry") and base and mt >= min(base[0] * 4, 48000))):
                    ceiling_length.append(r.get("question_id"))
                else:
                    budget.append(r.get("question_id"))
            else:
                other_length.append(r.get("question_id"))
        body = (r.get("response") or "").strip()
        if not body:
            empty.append(r.get("question_id"))
        elif len(body) < 10:
            short.append(r.get("question_id"))
        key = (mt, int(params.get("reasoning_budget_tokens") or 0))
        if base and key != base and not r.get("budget_retry"):
            off_protocol.append(r.get("question_id"))
        if r.get("dimension") == "zh_rp":
            system = (r.get("messages") or [{}])[0].get("content") or ""
            if isinstance(system, str) and "{'" in system:
                bad_prompt.append(r.get("question_id"))
    return {
        "rows": len(rows), "unique": len(seen), "duplicates": dups,
        "missing": sorted(set(expected) - seen), "extra": sorted(seen - set(expected)),
        "per_dimension": dict(sorted(per_dim.items())), "finish_reason": dict(finish),
        "budget_truncated": budget, "ceiling_length": ceiling_length, "other_length": other_length,
        "empty_body": empty, "short_body_lt10": short, "off_protocol": off_protocol, "bad_prompt": bad_prompt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track-dir", required=True, help="Path to v2/eval_delivery/zh or .../en")
    ap.add_argument("--model", action="append", default=None)
    args = ap.parse_args()

    tdir = Path(args.track_dir)
    manifest = json.loads((tdir / "manifest.json").read_text(encoding="utf-8"))
    expected = {}
    for dim, fname in manifest["files"].items():
        for l in (tdir / "questions" / fname).read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                expected[r["question_id"]] = dim

    models = args.model or manifest.get("models") or sorted(p.stem for p in (tdir / "outputs").glob("*.jsonl") if not p.stem.endswith("_errors"))
    print(f"[{manifest['version']}] expected questions: {len(expected)} | models: {models}")
    failures = 0
    report = {"version": manifest["version"], "expected": len(expected), "models": {}}
    for model in models:
        path = tdir / "outputs" / f"{model}.jsonl"
        if not path.exists():
            print(f"  [{model}] MISSING {path}")
            failures += 1
            continue
        res = audit_model(path, expected)
        report["models"][model] = res
        ok = (
            res["rows"] == len(expected) and not res["missing"] and not res["extra"]
            and not res["duplicates"] and not res["budget_truncated"]
            and not res["off_protocol"] and not res["bad_prompt"]
        )
        print(f"  [{model}] {'PASS' if ok else 'FAIL'} | rows={res['rows']}/{len(expected)} "
              f"finish={res['finish_reason']} budget_trunc={len(res['budget_truncated'])} "
              f"ceil={len(res['ceiling_length'])} other_len={len(res['other_length'])} "
              f"empty={len(res['empty_body'])} off_proto={len(res['off_protocol'])} bad_prompt={len(res['bad_prompt'])}")
        if not ok:
            failures += 1
    report["failures"] = failures
    (tdir / "audit_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"failures: {failures}")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
