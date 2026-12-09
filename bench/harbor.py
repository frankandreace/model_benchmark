"""Run a Harbor dataset (e.g. Terminal-Bench) for each model, from models.yaml entries."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from bench import config

# Inspect provider prefix -> (LiteLLM prefix, Harbor --api-format)
NATIVE = {
    "anthropic": ("anthropic", "anthropic_messages"),
    "openai": ("openai", "openai_chat_completions"),
    "google": ("gemini", "google_generate_content"),
}


def harbor_model_args(name: str) -> tuple[list[str], dict[str, str]]:
    """CLI args (+ extra env) that point Harbor's agent at a models.yaml entry."""
    spec = config.models()[name]
    inspect_model: str = spec["model"]
    provider, _, rest = inspect_model.partition("/")
    args: list[str] = []

    if spec.get("litellm_model"):
        args += ["-m", spec["litellm_model"]]
    elif provider == "openai-api":
        _label, _, model_id = rest.partition("/")
        args += ["-m", f"openai/{model_id}", "--api-format", "openai_chat_completions"]
    elif provider in NATIVE:
        prefix, fmt = NATIVE[provider]
        args += ["-m", f"{prefix}/{rest}", "--api-format", fmt]
    else:
        raise SystemExit(f"Model '{name}' ({inspect_model}): set litellm_model in models.yaml for Harbor")

    if spec.get("base_url"):
        args += ["--base-url", spec["base_url"]]
    if spec.get("api_key_env"):
        args += ["--api-key-name", spec["api_key_env"]]

    cfg = spec.get("config") or {}
    if "temperature" in cfg:
        args += ["--ak", f"temperature={cfg['temperature']}"]
    if "reasoning_effort" in cfg:
        args += ["--effort", str(cfg["reasoning_effort"])]
    return args, {}


def dataset_tasks(dataset: str) -> list[str]:
    """Task names of a Harbor registry dataset (exported once under ~/.cache/bench-harbor)."""
    out = Path.home() / ".cache" / "bench-harbor" / dataset.replace("@", "-")
    if not (out / ".complete").exists():
        subprocess.run(["harbor", "download", dataset, "-o", str(out)], check=True,
                       stdout=subprocess.DEVNULL)
        (out / ".complete").touch()
    return sorted(p.parent.name for p in out.rglob("task.toml"))


def pick_tasks(dataset: str, n: int, seed: int) -> list[str]:
    """n task names drawn at random; the same seed draws the same tasks."""
    import random

    names = dataset_tasks(dataset)
    if not names:
        raise SystemExit(f"{dataset}: no tasks found to sample from")
    return sorted(random.Random(seed).sample(names, min(n, len(names))))


def run_harbor(
    bench_name: str,
    spec: dict[str, Any],
    model_names: list[str],
    log_dir: str,
    limit: int | None,
    overrides: dict[str, Any],
    sample: int | None = None,
    seed: int = 0,
) -> bool:
    all_ok = True
    dataset = overrides.get("dataset", spec["dataset"])
    picked = pick_tasks(dataset, sample, seed) if sample is not None else []
    if picked:
        print(f"{bench_name}: {len(picked)} random tasks (seed {seed}): {', '.join(picked)}")
    for name in model_names:
        is_mock = config.models()[name]["model"].startswith("mockllm/")
        jobs_dir = Path(log_dir).resolve()
        jobs_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            "harbor", "run", "--yes",
            "-d", dataset,
            "--jobs-dir", str(jobs_dir),
            "--job-name", name,
            "-n", str(overrides.get("n_concurrent", spec.get("n_concurrent", 4))),
            "--max-retries", str(spec.get("max_retries", 2)),
        ]
        if is_mock:
            # Dry run: the "nop" agent does nothing, so the tests fail, but
            # dataset download, container build and verification all run.
            cmd += ["-a", "nop"]
        else:
            model_args, _ = harbor_model_args(name)
            cmd += ["-a", overrides.get("agent", spec.get("agent", "terminus-2")), *model_args]
        for kw in spec.get("agent_kwargs", []):
            cmd += ["--ak", kw]
        if limit is not None:
            cmd += ["-l", str(limit)]
        for t in picked:
            cmd += ["-i", t]
        cmd += [str(a) for a in spec.get("extra_args", [])]

        print(f"\n=== {bench_name}: {name} -> {jobs_dir / name}")
        print("$ " + " ".join(cmd))
        rc = subprocess.run(cmd, env=os.environ.copy()).returncode
        if rc != 0:
            print(f"!!! {bench_name}/{name} exited with {rc}; re-run with the same --run-name to resume")
            all_ok = False
    return all_ok
