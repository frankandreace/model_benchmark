"""Run each selected benchmark against every selected model.

Inspect benchmarks: one eval set per benchmark, all models in parallel inside
it, logs in logs/<run_name>/<benchmark>/. Harbor benchmarks: one Harbor job
per model in logs/<run_name>/<benchmark>/<model>/.

Re-running with the same --run-name resumes: finished samples are kept,
failed/unfinished ones are retried.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from bench import config


def _link_gdpval_output() -> None:
    """GDPval writes its submission folder next to its own source; point that into the project."""
    target = Path("gdpval_hf_upload").resolve()
    target.mkdir(exist_ok=True)
    try:
        import inspect_evals.gdpval as g

        link = Path(g.__file__).parent / "gdpval_hf_upload"
        if not link.is_symlink():
            link.symlink_to(target)
    except Exception:
        pass


def resolve_roles(spec: dict[str, Any], helpers: dict[str, str | None]) -> dict[str, str]:
    """Map role -> models.yaml name, expanding $judge / $user_sim."""
    out = {}
    for role, value in (spec.get("roles") or {}).items():
        if isinstance(value, str) and value.startswith("$"):
            name = helpers.get(value[1:])
            if not name:
                raise SystemExit(f"Role '{role}' needs {value}: pass --{value[1:].replace('_', '-')} "
                                 f"or set default_{value[1:]} in benchmarks.yaml")
            out[role] = name
        else:
            out[role] = value
    return out


def run(
    model_names: list[str],
    benchmarks: dict[str, dict[str, Any]],
    helpers: dict[str, str | None],
    limit: int | None,
    epochs: int | None,
    run_name: str | None,
    overrides: list[str],
    sample: int | None = None,
    seed: int = 0,
) -> bool:
    defaults = config.benchmarks_file()
    helpers = {k: v or defaults.get(f"default_{k}") for k, v in helpers.items()}
    model_map = {n: config.models()[n]["model"] for n in model_names if n in config.models()}
    models = [config.build_model(n) for n in model_names]

    task_overrides: dict[str, dict[str, Any]] = {}
    for item in overrides:
        key, _, raw = item.partition("=")
        bench, _, arg = key.partition(".")
        if arg and bench not in benchmarks and f"{bench}-deterministic" in benchmarks:
            bench = f"{bench}-deterministic"
        if not arg or bench not in benchmarks:
            raise SystemExit(f"-T expects <benchmark>.<arg>=<value>, got '{item}'")
        task_overrides.setdefault(bench, {})[arg] = config.parse_value(raw)

    run_name = run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
    _link_gdpval_output()
    all_ok = True

    for bench_name, spec in benchmarks.items():
        try:
            ok = _run_one(bench_name, spec, model_names, models, model_map, helpers,
                          limit, epochs, run_name, task_overrides, sample, seed)
        except Exception as ex:  # one broken benchmark must not stop the others
            print(f"!!! {bench_name} failed: {type(ex).__name__}: {ex}")
            ok = False
        all_ok = all_ok and ok
        if not ok:
            print(f"!!! {bench_name} did not finish cleanly; re-run with --run-name {run_name} to resume")

    print("\nDone. View logs:  docker compose --profile viewer up viewer   (http://localhost:7575)")
    print("Summary table:    docker compose run --rm bench report")
    return all_ok


def _run_one(bench_name, spec, model_names, models, model_map, helpers,
             limit, epochs, run_name, task_overrides, sample=None, seed=0) -> bool:
    from inspect_ai import eval_set

    log_dir = f"logs/{run_name}/{bench_name}"
    if spec.get("runner") == "harbor":
        from bench.harbor import run_harbor

        return run_harbor(bench_name, spec, model_names, log_dir, limit, task_overrides.get(bench_name, {}),
                          sample=sample, seed=seed)

    roles = resolve_roles(spec, helpers)
    role_models = {role: config.build_model(name) for role, name in roles.items()}
    task_args = {**(spec.get("args") or {}), **task_overrides.get(bench_name, {})}
    eval_opts: dict[str, Any] = dict(spec.get("eval") or {})
    if limit is not None:
        eval_opts["limit"] = limit
    if epochs is not None:
        eval_opts["epochs"] = epochs
    if sample is not None:
        # Shuffle with the seed, then keep the first N: a random draw that
        # the same seed reproduces (and that a resumed run finds again).
        eval_opts["limit"] = sample
        eval_opts["sample_shuffle"] = seed

    role_txt = ", ".join(f"{r}={n}" for r, n in roles.items())
    pick = f" | {sample} random samples, seed {seed}" if sample is not None else ""
    print(f"\n=== {bench_name}: {', '.join(model_names)}"
          f"{f' | {role_txt}' if roles else ''}{pick} -> {log_dir}")

    ok, _ = eval_set(
        tasks=spec["task"],
        task_args=task_args,
        model=models,
        model_roles=role_models or None,
        log_dir=log_dir,
        metadata={
            "benchmark": bench_name,
            "models": model_map,
            "roles": roles,
            "multi_task": isinstance(spec["task"], list),
            "run_name": run_name,
            "sample": {"n": sample, "seed": seed} if sample is not None else None,
        },
        **eval_opts,
    )
    return ok
