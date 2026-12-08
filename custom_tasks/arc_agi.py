"""ARC-AGI (static grid puzzles), public evaluation set.

version=2: ARC-AGI-2, 120 tasks (github.com/arcprize/ARC-AGI-2)
version=1: ARC-AGI-1, 400 tasks (github.com/fchollet/ARC-AGI)

Scoring follows the ARC Prize rules for static ARC: each test input gets two
attempts (pass@2, here 2 epochs reduced with max), an attempt is right only if
the whole output grid matches exactly, and a task's score is the fraction of
its test inputs solved. The headline metric averages per task.

ARC-AGI-3 (interactive game environments, 2026) needs ARC Prize's agent SDK
and API key and is not covered here.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

from inspect_ai import Epochs, Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Metric,
    SampleScore,
    Score,
    Target,
    accuracy,
    metric,
    scorer,
    stderr,
    value_to_float,
)
from inspect_ai.solver import TaskState, generate

REPOS = {
    1: ("https://github.com/fchollet/ARC-AGI", "data/evaluation"),
    2: ("https://github.com/arcprize/ARC-AGI-2", "data/evaluation"),
}
CACHE = Path("/cache/hf/arc-agi")

PROMPT = """You are solving an ARC-AGI puzzle. Each example maps an input grid to an output grid using the same hidden rule. Grids are lists of rows; each cell is a colour 0-9.

{examples}

Apply the rule to this test input:
{test}

Think as long as you need. End your reply with the output grid as JSON (a list of lists of integers), and nothing after it."""


def _grid(g: list[list[int]]) -> str:
    return "\n".join(json.dumps(row) for row in g)


def _repo(version: int, revision: str) -> Path:
    url, sub = REPOS[version]
    dest = CACHE / f"v{version}-{revision}"
    if not dest.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", "--filter=blob:none", url, str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", revision], check=True)
    return dest / sub


def _dataset(version: int, revision: str) -> MemoryDataset:
    samples = []
    for path in sorted(_repo(version, revision).glob("*.json")):
        data = json.loads(path.read_text())
        examples = "\n\n".join(
            f"Example {i}\nInput:\n{_grid(p['input'])}\nOutput:\n{_grid(p['output'])}"
            for i, p in enumerate(data["train"], 1)
        )
        for j, test in enumerate(data["test"]):
            samples.append(
                Sample(
                    id=f"{path.stem}_{j}",
                    input=PROMPT.format(examples=examples, test=_grid(test["input"])),
                    target=json.dumps(test["output"]),
                    metadata={"task_id": path.stem, "test_index": j},
                )
            )
    return MemoryDataset(samples, name=f"arc-agi-{version}")


def _last_grid(text: str) -> list[list[int]] | None:
    # Scan for the last parseable list-of-lists in the reply.
    for match in reversed(list(re.finditer(r"\[\s*\[", text))):
        start, depth = match.start(), 0
        for k in range(start, len(text)):
            depth += {"[": 1, "]": -1}.get(text[k], 0)
            if depth == 0:
                try:
                    grid = json.loads(text[start : k + 1])
                except json.JSONDecodeError:
                    break
                if isinstance(grid, list) and all(isinstance(r, list) for r in grid):
                    return grid
                break
    return None


@metric
def task_score() -> Metric:
    """Mean over tasks of the fraction of each task's test inputs solved (ARC Prize scoring)."""
    to_float = value_to_float()

    def compute(scores: list[SampleScore]) -> float:
        per_task: dict[str, list[float]] = defaultdict(list)
        for s in scores:
            tid = (s.sample_metadata or {}).get("task_id", s.sample_id)
            per_task[tid].append(to_float(s.score.value))
        return sum(sum(v) / len(v) for v in per_task.values()) / max(len(per_task), 1)

    return compute


@scorer(metrics=[task_score(), accuracy(), stderr()])
def grid_match():
    async def score(state: TaskState, target: Target) -> Score:
        grid = _last_grid(state.output.completion)
        ok = grid is not None and grid == json.loads(target.text)
        return Score(value=CORRECT if ok else INCORRECT, answer=json.dumps(grid) if grid else None)

    return score


@task
def arc_agi(version: int = 2, revision: str = "main", attempts: int = 2) -> Task:
    return Task(
        dataset=_dataset(version, revision),
        solver=generate(),
        scorer=grid_match(),
        epochs=Epochs(attempts, "max"),
    )
