"""Summarise every run under logs/ (Inspect logs + Harbor jobs) into one table."""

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


def _inspect_rows(log_dir: str) -> list[dict]:
    from inspect_ai.log import list_eval_logs, read_eval_log

    rows = []
    for info in list_eval_logs(log_dir, recursive=True):
        log = read_eval_log(info, header_only=True)
        meta = log.eval.metadata or {}
        names = {v: k for k, v in (meta.get("models") or {}).items()}
        value, err, metric = _metric(log.results)
        usage = log.stats.model_usage.get(log.eval.model) if log.stats else None
        bench = meta.get("benchmark", log.eval.task)
        if meta.get("multi_task"):  # e.g. τ²-bench: one column per domain
            bench = f"{bench}:{log.eval.task.split('/')[-1]}"
        rows.append({
            "benchmark": bench,
            "model": names.get(log.eval.model, log.eval.model),
            "score": value,
            "stderr": err,
            "metric": metric,
            "samples": f"{log.results.completed_samples}/{log.results.total_samples}" if log.results else "",
            "epochs": (log.eval.config.epochs or 1) if log.eval.config else 1,
            "status": log.status,
            "helpers": json.dumps(meta.get("roles") or {}),
            "input_tokens": usage.input_tokens if usage else None,
            "output_tokens": usage.output_tokens if usage else None,
            "run": meta.get("run_name"),
            "started": log.stats.started_at if log.stats else None,
            "log": str(info.name),
        })
    return rows


def _harbor_rows(log_dir: str) -> list[dict]:
    """Harbor job folders: logs/<run>/<benchmark>/<model>/result.json."""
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
            "input_tokens": stats.get("n_input_tokens"),
            "output_tokens": stats.get("n_output_tokens"),
            "run": run,
            "started": data.get("started_at"),
            "log": str(path.parent),
        })
    return rows


def report(log_dir: str, out: str) -> None:
    rows = _inspect_rows(log_dir) + _harbor_rows(log_dir)
    if not rows:
        print(f"No logs found under {log_dir}/")
        return
    df = pd.DataFrame(rows)
    df["started"] = pd.to_datetime(df["started"], utc=True, errors="coerce")
    df = df.sort_values("started")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    ok = df[df.status == "success"]
    latest = (ok if not ok.empty else df).groupby(["benchmark", "model"]).tail(1)
    pivot = latest.pivot(index="model", columns="benchmark", values="score")
    print("Latest successful score per model x benchmark:\n")
    print(pivot.to_markdown(floatfmt=".3f"))
    print(f"\nAll runs (stderr, tokens, judge/user-sim, status): {out}")

    from bench import config
    from bench.plots import plot_scores

    charts = plot_scores(
        latest,
        Path(out).parent,
        model_order=list(config.models()),
        bench_order=list(config.benchmarks_file().get("benchmarks", {})),
    )
    print("Charts: " + ", ".join(str(p) for p in charts))
