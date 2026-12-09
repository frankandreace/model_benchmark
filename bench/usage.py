"""Per-question token and timing records from Inspect logs and Harbor jobs.

Timing definitions (all in seconds, per question = summed over its epochs):

  model_s    time inside the TESTED model's own successful API calls
             (Inspect ModelEvent.working_time: excludes failed attempts,
             retry backoff, rate-limit waits, tool runs and the judge).
             This is the number to compare model speed with. It still
             includes provider/server-side queueing, so a server handling
             8 concurrent requests answers each one slower than with 1.
  working_s  Inspect sample working time: model + tools + sandbox + judge,
             minus time spent waiting for retries, rate limits or a free
             connection/sandbox slot.
  wall_s     Inspect sample total time, waits included.
  run_wall_s the benchmark run for that model, first sample start to last
             sample end (models in one eval set run concurrently).

Harbor (Terminal-Bench) does not time individual model calls: model_s is
left empty and agent_s (the agent phase: model calls + terminal commands)
is reported instead.

Tokens: the tested model's input / output / reasoning / cache-read tokens
from its own calls; helper_tokens are the judge's or simulated user's.
"""

from __future__ import annotations

import json
import os
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

CACHE_VERSION = 1


def _num(x) -> float:
    return float(x or 0)


def _inspect_questions(path: str) -> dict:
    from inspect_ai.log import read_eval_log_samples
    from inspect_ai.scorer import value_to_float

    to_float = value_to_float()
    per_q: dict[str, dict] = {}
    first, last = None, None
    for s in read_eval_log_samples(path, all_samples_required=False, exclude_fields={"messages", "store"}):
        if s.started_at and (first is None or str(s.started_at) < first):
            first = str(s.started_at)
        if s.completed_at and (last is None or str(s.completed_at) > last):
            last = str(s.completed_at)
        q = per_q.setdefault(str(s.id), defaultdict(float, question=str(s.id), epochs=0))
        q["epochs"] += 1
        q["wall_s"] += _num(s.total_time)
        q["working_s"] += _num(s.working_time)
        for score in (s.scores or {}).values():  # first scorer is the headline one
            try:
                q["score_sum"] += to_float(score.value)
            except Exception:
                pass
            break
        if s.error:
            q["errors"] += 1
        if s.limit:
            q["hit_limit"] += 1
        for ev in s.events or []:
            if getattr(ev, "event", None) != "model":
                continue
            usage = ev.output.usage if ev.output else None
            tokens = (usage.input_tokens + usage.output_tokens) if usage else 0
            if ev.role is None:  # the model under test
                q["model_calls"] += 1
                q["model_s"] += _num(ev.working_time)
                q["retries"] += _num(ev.retries)
                if usage:
                    q["tokens_in"] += usage.input_tokens
                    q["tokens_out"] += usage.output_tokens
                    q["tokens_reasoning"] += _num(usage.reasoning_tokens)
                    q["tokens_cache_read"] += _num(usage.input_tokens_cache_read)
            else:  # judge / simulated user
                q["helper_tokens"] += tokens
                q["helper_s"] += _num(ev.working_time)
    for q in per_q.values():
        q["score"] = q.pop("score_sum", 0.0) / q["epochs"] if q["epochs"] else None
    # Span of the samples in this log. If the run was resumed, it includes the gap.
    return {"questions": [dict(q) for q in per_q.values()],
            "run_wall_s": _secs(first, last) if first and last else None}


def _ts(s: str | None) -> datetime | None:
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _secs(a: str | None, b: str | None) -> float:
    ta, tb = _ts(a), _ts(b)
    return (tb - ta).total_seconds() if ta and tb else 0.0


def harbor_questions(job_dir: Path) -> list[dict]:
    out = []
    for p in sorted(job_dir.glob("*/result.json")):
        try:
            t = json.loads(p.read_text())
        except Exception:
            continue
        if "trial_name" not in t:
            continue
        ar = t.get("agent_result") or {}
        ae = t.get("agent_execution") or {}
        reward = ((t.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        out.append({
            "question": t.get("task_name") or t["trial_name"],
            "epochs": 1,
            "wall_s": _secs(t.get("started_at"), t.get("finished_at")),
            "agent_s": _secs(ae.get("started_at"), ae.get("finished_at")),
            "model_s": None,
            "tokens_in": _num(ar.get("n_input_tokens")),
            "tokens_out": _num(ar.get("n_output_tokens")),
            "tokens_cache_read": _num(ar.get("n_cache_tokens")),
            "score": reward,
            "errors": 1.0 if t.get("exception_info") else 0.0,
        })
    return out


class Cache:
    """Per-log question records, keyed by path + size + mtime."""

    def __init__(self, path: Path):
        self.path = path
        try:
            data = json.loads(path.read_text())
            self.data = data["entries"] if data.get("version") == CACHE_VERSION else {}
        except Exception:
            self.data = {}

    def entry(self, log_path: str) -> dict:
        st = os.stat(log_path)
        key = f"{log_path}|{st.st_size}|{st.st_mtime_ns}"
        if key not in self.data:
            self.data = {k: v for k, v in self.data.items() if not k.startswith(f"{log_path}|")}
            self.data[key] = _inspect_questions(log_path)
        return self.data[key]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"version": CACHE_VERSION, "entries": self.data}))


def summarize(questions: list[dict]) -> dict:
    """Aggregate one benchmark x model run."""
    if not questions:
        return {}
    n = len(questions)

    def col(k):
        return [q[k] for q in questions if q.get(k) is not None]

    def med(k):
        v = col(k)
        return statistics.median(v) if v else None

    def mean(k):
        v = col(k)
        return sum(v) / len(v) if v else None

    def p90(k):
        v = sorted(col(k))
        return v[min(len(v) - 1, int(0.9 * len(v)))] if v else None

    tok = [q.get("tokens_in", 0) + q.get("tokens_out", 0) for q in questions]
    model_s = col("model_s")
    total_out = sum(col("tokens_out"))
    return {
        "questions": n,
        "tokens_total": sum(tok),
        "tokens_in": sum(col("tokens_in")),
        "tokens_out": total_out,
        "tokens_reasoning": sum(col("tokens_reasoning")),
        "tokens_cache_read": sum(col("tokens_cache_read")),
        "tokens_per_q_mean": sum(tok) / n,
        "tokens_per_q_median": statistics.median(tok),
        "model_s_total": sum(model_s) if model_s else None,
        "model_s_per_q_mean": mean("model_s"),
        "model_s_per_q_median": med("model_s"),
        "model_s_per_q_p90": p90("model_s"),
        "agent_s_per_q_mean": mean("agent_s"),
        "working_s_per_q_mean": mean("working_s"),
        "wall_s_per_q_mean": mean("wall_s"),
        "out_tokens_per_model_s": (total_out / sum(model_s)) if model_s and sum(model_s) > 0 else None,
        "model_calls": sum(col("model_calls")),
        "retries": sum(col("retries")),
        "helper_tokens": sum(col("helper_tokens")),
        "errors": sum(col("errors")),
    }
