"""Summarise every run under logs/ (Inspect logs + Harbor jobs).

Writes next to --out: summary.csv (one row per benchmark x model x log, with
score, tokens and timing), per_question.csv (one row per question), and the
score and usage charts. Timing and token definitions: bench/usage.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PREFERRED = ("task_score", "accuracy", "mean")


def _metric(results) -> tuple[float | None, float | None, str]:
    if not results or not results.scores:
        return None, None, ""
    score = results.scores[0]
    m = score.metrics
    main = next((k for k in PREFERRED if k in m), next(iter(m), None))
    err = m.get("stderr")
    return (m[main].value if main else None), (err.value if err else None), f"{score.name}/{main}"


def _inspect_rows(log_dir: str, cache, per_question: list[dict]) -> list[dict]:
    from inspect_ai.log import list_eval_logs, read_eval_log

    from bench.usage import summarize

    rows = []
    for info in list_eval_logs(log_dir, recursive=True):
        log = read_eval_log(info, header_only=True)
        meta = log.eval.metadata or {}
        names = {v: k for k, v in (meta.get("models") or {}).items()}
        value, err, metric = _metric(log.results)
        bench = meta.get("benchmark", log.eval.task)
        if meta.get("multi_task"):  # e.g. τ²-bench: one column per domain
            bench = f"{bench}:{log.eval.task.split('/')[-1]}"
        model = names.get(log.eval.model, log.eval.model)
        local = info.name.removeprefix("file://")
        entry = cache.entry(local)
        for q in entry["questions"]:
            per_question.append({"benchmark": bench, "model": model, "run": meta.get("run_name"), **q, "log": local})
        rows.append({
            "benchmark": bench,
            "model": model,
            "score": value,
            "stderr": err,
            "metric": metric,
            "samples": f"{log.results.completed_samples}/{log.results.total_samples}" if log.results else "",
            "epochs": (log.eval.config.epochs or 1) if log.eval.config else 1,
            "status": log.status,
            "helpers": json.dumps(meta.get("roles") or {}),
            "run": meta.get("run_name"),
            "started": log.stats.started_at if log.stats else None,
            "run_wall_s": entry["run_wall_s"],
            **summarize(entry["questions"]),
            "log": local,
        })
    return rows


def _harbor_rows(log_dir: str, per_question: list[dict]) -> list[dict]:
    """Harbor job folders: logs/<run>/<benchmark>/<model>/result.json."""
    from bench.usage import _secs, harbor_questions, summarize

    rows = []
    for path in Path(log_dir).rglob("result.json"):  # any --log-dir depth; trial results filtered below
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        if "stats" not in data or "n_total_trials" not in data:
            continue  # a trial result, not a job result
        stats = data["stats"]
        evals = stats.get("evals") or {}
        ev = next(iter(evals.values()), {})
        metrics = (ev.get("metrics") or [{}])[0]
        value = metrics.get("mean", next(iter(metrics.values()), None))
        # Layout written by bench/harbor.py: <run>/<benchmark>/<model>/result.json
        model, bench, run = path.parent.name, path.parent.parent.name, path.parent.parent.parent.name
        done = stats.get("n_completed_trials", ev.get("n_trials", 0))
        questions = harbor_questions(path.parent)
        for q in questions:
            per_question.append({"benchmark": bench, "model": model, "run": run, **q, "log": str(path.parent)})
        rows.append({
            "benchmark": bench,
            "model": model,
            "score": value,
            "stderr": None,
            "metric": "harbor/mean_reward",
            "samples": f"{done}/{data['n_total_trials']}",
            "epochs": 1,
            "status": "success" if data.get("finished_at") and done == data["n_total_trials"] else "incomplete",
            "helpers": "{}",
            "run": run,
            "started": data.get("started_at"),
            "run_wall_s": _secs(data.get("started_at"), data.get("finished_at")),
            **summarize(questions),
            "log": str(path.parent),
        })
    return rows


def _fmt_s(x) -> str:
    if x is None or pd.isna(x):
        return "–"
    x = float(x)
    return f"{x:.1f}s" if x < 120 else (f"{x / 60:.1f}m" if x < 7200 else f"{x / 3600:.1f}h")


def _fmt_tok(x) -> str:
    if x is None or pd.isna(x):
        return "–"
    x = float(x)
    return f"{x:,.0f}" if x < 10_000 else (f"{x / 1e3:.1f}K" if x < 1e6 else f"{x / 1e6:.2f}M")


def report(log_dir: str, out: str) -> None:
    from bench.usage import Cache

    out_dir = Path(out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Cache(out_dir / ".usage-cache.json")
    per_question: list[dict] = []
    rows = _inspect_rows(log_dir, cache, per_question) + _harbor_rows(log_dir, per_question)
    cache.save()
    if not rows:
        print(f"No logs found under {log_dir}/")
        return
    df = pd.DataFrame(rows)
    df["started"] = pd.to_datetime(df["started"], utc=True, errors="coerce")
    df = df.sort_values("started")
    df.to_csv(out, index=False)
    pq_path = out_dir / "per_question.csv"
    pd.DataFrame(per_question).to_csv(pq_path, index=False)

    ok = df[df.status == "success"]
    latest = (ok if not ok.empty else df).groupby(["benchmark", "model"]).tail(1)
    pivot = latest.pivot(index="model", columns="benchmark", values="score")
    print("Latest successful score per model x benchmark:\n")
    print(pivot.to_markdown(floatfmt=".3f"))

    print("\nTokens and time, latest run per model x benchmark (per question = median):\n")
    usage = latest.assign(
        tokens=latest["tokens_total"].map(_fmt_tok),
        tok_per_q=latest["tokens_per_q_median"].map(_fmt_tok),
        model_time=latest["model_s_total"].map(_fmt_s),
        model_per_q=latest["model_s_per_q_median"].map(_fmt_s),
        agent_per_q=latest["agent_s_per_q_mean"].map(_fmt_s) if "agent_s_per_q_mean" in latest else "–",
        run_wall=latest["run_wall_s"].map(_fmt_s),
        retries=latest["retries"].fillna(0).astype(int),
    )[["benchmark", "model", "questions", "tokens", "tok_per_q", "model_time", "model_per_q", "agent_per_q", "run_wall", "retries"]]
    print(usage.to_markdown(index=False))

    totals = latest.groupby("model").agg(
        benchmarks=("benchmark", "nunique"), questions=("questions", "sum"),
        tokens=("tokens_total", "sum"), tokens_out=("tokens_out", "sum"),
        model_time=("model_s_total", "sum"), run_wall=("run_wall_s", "sum"),
        helper_tokens=("helper_tokens", "sum"), retries=("retries", "sum"),
    ).reset_index()
    for c in ("tokens", "tokens_out", "helper_tokens"):
        totals[c] = totals[c].map(_fmt_tok)
    for c in ("model_time", "run_wall"):
        totals[c] = totals[c].map(_fmt_s)
    print("\nTotals per model (latest runs; run_wall adds up each benchmark's span):\n")
    print(totals.to_markdown(index=False))
    print(f"\nAll runs: {out}   Per question: {pq_path}")

    from bench import config
    from bench.plots import plot_scores, plot_usage

    order = dict(model_order=list(config.models()),
                 bench_order=list(config.benchmarks_file().get("benchmarks", {})))
    charts = plot_scores(latest, out_dir, **order) + plot_usage(latest, out_dir, **order)
    print("Charts: " + ", ".join(str(p) for p in charts))
