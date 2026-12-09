"""Download benchmark datasets (and optionally sandbox images) ahead of a run."""

from __future__ import annotations

import importlib.util
import re
import subprocess
from pathlib import Path
from typing import Any

from bench import config


def load_task(task: str, args: dict[str, Any]):
    """Instantiate a task from 'pkg/name' or 'path/file.py@func' (loads its dataset)."""
    if "@" in task or task.endswith(".py"):
        path, _, func = task.partition("@")
        spec = importlib.util.spec_from_file_location(Path(path).stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return getattr(module, func)(**args)
    # Inspect has no public "create task by registry name" yet.
    from inspect_ai._eval.registry import task_create

    return task_create(task, **args)


def _compose_files(task) -> set[str]:
    files: set[str] = set()
    for sample in task.dataset:
        sb = sample.sandbox or task.sandbox
        cfg = getattr(sb, "config", None)
        if isinstance(cfg, str) and Path(cfg).is_file() and cfg.endswith((".yaml", ".yml")):
            files.add(cfg)
    return files


def _sandbox_images(task) -> set[str]:
    """Images to pull: compose files that build their image locally are built instead."""
    images: set[str] = set()
    for cfg in _compose_files(task):
        text = Path(cfg).read_text()
        if not re.search(r"^\s*build:", text, re.M):
            images.update(re.findall(r"^\s*image:\s*['\"]?([^\s'\"]+)", text, re.M))
    return images


def _compose_builds(task) -> set[str]:
    return {cfg for cfg in _compose_files(task) if re.search(r"^\s*build:", Path(cfg).read_text(), re.M)}


def _sandbox_dockerfiles(task) -> set[str]:
    sb = task.sandbox
    cfg = getattr(sb, "config", None)
    if isinstance(cfg, str) and Path(cfg).name.lower().endswith("dockerfile"):
        return {cfg}
    return set()


def prefetch(benchmarks: dict[str, dict[str, Any]], images: bool) -> None:
    for name, spec in benchmarks.items():
        if spec.get("runner") == "harbor":
            print(f"\n=== {name} (harbor {spec['dataset']})")
            subprocess.run(["harbor", "download", spec["dataset"], "--cache"], check=False)
            continue
        tasks = spec["task"] if isinstance(spec["task"], list) else [spec["task"]]
        for task_name in tasks:
            print(f"\n=== {name} ({task_name})")
            task = load_task(task_name, spec.get("args") or {})
            print(f"dataset ready: {len(task.dataset)} samples")
            if not images:
                continue
            for dockerfile in sorted(_sandbox_dockerfiles(task)):
                print(f"building sandbox image from {dockerfile} (can take ~10 min the first time)")
                subprocess.run(["docker", "build", "-f", dockerfile, str(Path(dockerfile).parent)], check=True)
            for cfg in sorted(_compose_builds(task)):
                print(f"building sandbox image from {cfg} (first build can take a long time)")
                subprocess.run(["docker", "compose", "-f", cfg, "build"], check=True)
            imgs = sorted(_sandbox_images(task))
            for i, img in enumerate(imgs, 1):
                print(f"[{i}/{len(imgs)}] docker pull {img}")
                subprocess.run(["docker", "pull", "-q", img], check=False)


def list_all() -> None:
    print("Models (config/models.yaml):")
    for n, m in config.models().items():
        print(f"  {n:32s} {m['model']}  {m.get('base_url', '')}")
    print("\nBenchmarks (config/benchmarks.yaml):")
    for n, b in config.benchmarks_file().get("benchmarks", {}).items():
        what = f"harbor {b['dataset']}" if b.get("runner") == "harbor" else b["task"]
        roles = f"  roles: {b['roles']}" if b.get("roles") else ""
        print(f"  {n:20s} {what}{roles}")
    print("\nAll inspect_evals tasks installed in this image (add any to benchmarks.yaml):")
    try:
        from importlib.metadata import version

        from inspect_ai._util.registry import registry_find

        import inspect_evals._registry  # noqa: F401  (registers every task)

        names = sorted(
            {getattr(t, "__registry_info__").name for t in registry_find(lambda i: i.type == "task")}
        )
        print(f"  inspect_evals {version('inspect_evals')}: {len(names)} tasks")
        for i in range(0, len(names), 4):
            print("  " + "  ".join(f"{n:38s}" for n in names[i : i + 4]))
    except Exception as ex:  # registry internals may move between versions
        print(f"  (could not enumerate: {ex}); see https://ukgovernmentbeis.github.io/inspect_evals/")
