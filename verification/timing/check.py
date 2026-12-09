"""Check the report's token and timing numbers against the fake server's known values.

Run by verification/timing/run.sh after two benchmarks ran against the fake
server (DELAY s per call, 100 prompt + 50 completion tokens per call):

  arc_agi_2         1 model call per attempt, 2 attempts per question, no judge
  imo_answerbench   1 model call per question + 1 judge call (same server)

Both run with max_connections=1 and several samples in flight, so samples
queue for the connection: wall_s must exceed model_s, while model_s must
stay at calls x DELAY.
"""

from __future__ import annotations

import csv
import sys

DELAY = float(sys.argv[2])
rows = list(csv.DictReader(open(sys.argv[1])))
TOL = 0.15  # 15% of DELAY per call: HTTP + JSON overhead on localhost
failures = []


def check(cond: bool, msg: str) -> None:
    print(("OK    " if cond else "FAIL  ") + msg)
    if not cond:
        failures.append(msg)


expected = {"arc_agi_2": (2, 0), "imo_answerbench": (1, 1)}  # (model calls, judge calls) per question
for bench, (calls, judge_calls) in expected.items():
    qs = [r for r in rows if r["benchmark"] == bench]
    check(len(qs) > 0, f"{bench}: {len(qs)} questions in per_question.csv")
    for r in qs:
        f = {k: float(r[k]) if r.get(k) not in ("", None) else 0.0 for k in
             ("model_s", "working_s", "wall_s", "tokens_in", "tokens_out", "helper_tokens", "model_calls")}
        q = f"{bench}/{r['question']}"
        check(f["model_calls"] == calls, f"{q}: {f['model_calls']:.0f} model calls (expect {calls})")
        check(f["tokens_in"] == 100 * calls and f["tokens_out"] == 50 * calls,
              f"{q}: tokens in/out {f['tokens_in']:.0f}/{f['tokens_out']:.0f} (expect {100 * calls}/{50 * calls})")
        check(f["helper_tokens"] == 150 * judge_calls,
              f"{q}: judge tokens {f['helper_tokens']:.0f} kept separate (expect {150 * judge_calls})")
        lo, hi = calls * DELAY, calls * DELAY * (1 + TOL) + 0.05
        check(lo - 0.01 <= f["model_s"] <= hi,
              f"{q}: model_s {f['model_s']:.3f} within [{lo:.2f}, {hi:.2f}] (calls x delay, judge excluded)")
        check(f["working_s"] >= f["model_s"] - 0.01,
              f"{q}: working_s {f['working_s']:.3f} >= model_s")
        check(f["wall_s"] >= f["working_s"] - 0.01, f"{q}: wall_s {f['wall_s']:.3f} >= working_s")

queued = [r for r in rows if float(r["wall_s"] or 0) > float(r["working_s"] or 0) + DELAY * 0.5]
check(len(queued) > 0, f"{len(queued)} questions show queueing (wall_s > working_s): waits are excluded from working/model time")
print(f"\n{'PASS' if not failures else 'FAIL'}: {len(failures)} failed checks")
sys.exit(1 if failures else 0)
