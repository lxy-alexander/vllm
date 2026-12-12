"""Summarize an RSI journal: how the time was spent and what it bought.

    python -m vllm_hotswap.journal_report rsi_journal.jsonl

wait_s is time inside trials and accepts (the runtime), idle_s the time
between them (the agent thinking and editing). holdout_vs_start after each
accept is the accepted code's holdout time against the code at startup.
"""

from __future__ import annotations

import collections
import json
import sys


def report(path: str) -> dict:
    rows = [json.loads(line) for line in open(path) if line.strip()]
    rows = [r for r in rows if "started" in r and "ended" in r]
    if not rows:
        return {"entries": 0}
    span = rows[-1]["ended"] - rows[0]["started"]
    wait = sum(r["ended"] - r["started"] for r in rows)
    idle = sum(r["idle_s"] for r in rows[1:])
    trials = [r for r in rows if r.get("event") != "accept"]
    accepts = [r for r in rows if r.get("event") == "accept"]
    hours = span / 3600 or float("nan")
    return {
        "entries": len(rows), "span_s": round(span, 1),
        "trials": len(trials), "trials_per_hour": round(len(trials) / hours, 1),
        "verdicts": dict(collections.Counter(r.get("verdict") for r in trials)),
        "wait_s": round(wait, 1), "idle_s": round(idle, 1),
        "wait_share": round(wait / (wait + idle), 3) if wait + idle else None,
        "median_trial_s": round(sorted(r["ended"] - r["started"] for r in trials)[
            len(trials) // 2], 3) if trials else None,
        "accepts": {s: n for s, n in collections.Counter(
            r.get("status") for r in accepts).items()},
        "holdout_vs_start": [(round(r["ended"] - rows[0]["started"], 1),
                              r["holdout_vs_start"]) for r in accepts
                             if r.get("status") == "accepted" and "holdout_vs_start" in r],
    }


def main() -> None:
    print(json.dumps(report(sys.argv[1]), indent=1))


if __name__ == "__main__":
    main()
