"""Load config/models.yaml and config/benchmarks.yaml."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(os.environ.get("BENCH_CONFIG_DIR", "config"))


def _load(name: str) -> dict[str, Any]:
    return yaml.safe_load((CONFIG_DIR / name).read_text()) or {}


def models() -> dict[str, dict[str, Any]]:
    return _load("models.yaml").get("models", {})


def benchmarks_file() -> dict[str, Any]:
    return _load("benchmarks.yaml")


def select_benchmarks(spec: str) -> dict[str, dict[str, Any]]:
    all_b = benchmarks_file().get("benchmarks", {})
    if spec == "all":
        return all_b
    names = [s.strip() for s in spec.split(",") if s.strip()]
    missing = [n for n in names if n not in all_b]
    if missing:
        raise SystemExit(f"Unknown benchmark(s) {missing}. Configured: {sorted(all_b)}")
    return {n: all_b[n] for n in names}


def deterministic_only(benchmarks: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Keep benchmarks whose score comes from a program, not a model.

    A benchmark is deterministic when it has no `roles` (no judge, no
    simulated user), unless it says `deterministic: false`. A judged
    benchmark with a program-graded part declares it under `deterministic:`
    (args/eval overrides); it then runs as `<name>-deterministic` without roles.
    """
    out: dict[str, dict[str, Any]] = {}
    for name, spec in benchmarks.items():
        det = spec.get("deterministic")
        if det is False:
            continue
        if isinstance(det, dict):
            sub = {k: v for k, v in spec.items() if k not in ("roles", "deterministic")}
            sub["args"] = {**(spec.get("args") or {}), **(det.get("args") or {})}
            sub["eval"] = {**(spec.get("eval") or {}), **(det.get("eval") or {})}
            out[f"{name}-deterministic"] = sub
        elif not spec.get("roles"):
            out[name] = spec
    skipped = sorted(set(benchmarks) - {n.removesuffix("-deterministic") for n in out})
    if skipped:
        print(f"--deterministic: skipping judge / simulated-user benchmarks: {', '.join(skipped)}")
    if not out:
        raise SystemExit("--deterministic: none of the selected benchmarks is program-graded")
    return out


def build_model(name: str):
    """Turn a models.yaml entry into an Inspect Model."""
    from inspect_ai.model import GenerateConfig, get_model

    all_m = models()
    if name not in all_m:
        raise SystemExit(f"Unknown model '{name}'. Configured: {sorted(all_m)}")
    spec = all_m[name]

    api_key = None
    if key_env := spec.get("api_key_env"):
        api_key = os.environ.get(key_env)
        if not api_key:
            raise SystemExit(f"Model '{name}' needs ${key_env} (set it in .env)")

    cfg = dict(spec.get("config") or {})
    if "max_connections" in spec:
        cfg["max_connections"] = spec["max_connections"]

    kwargs: dict[str, Any] = dict(spec.get("model_args") or {})
    if spec.get("base_url"):
        kwargs["base_url"] = spec["base_url"]
    if api_key:
        kwargs["api_key"] = api_key

    # memoize=False: two entries pointing at the same model string with
    # different endpoints must stay distinct Model objects.
    return get_model(spec["model"], config=GenerateConfig(**cfg), memoize=False, **kwargs)


def parse_value(raw: str) -> Any:
    """Parse a CLI value as YAML so true/3/[a,b] get their natural types."""
    return yaml.safe_load(raw)
