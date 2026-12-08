"""FrontierScience graded by the model bound to the `grader` role.

inspect_evals' FrontierScience takes the grader as a task argument and, when
none is given, lets the model under test grade its own research answers. This
wrapper keeps the task as-is and resolves the grader from the `grader` role
at scoring time, so `--judge` picks it like every other benchmark.
"""

from __future__ import annotations

from inspect_ai import Task, task, task_with
from inspect_ai.model import get_model
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer, stderr
from inspect_ai.solver import TaskState


@scorer(metrics=[mean(), stderr()])
def frontierscience_role_scorer(judge_role: str = "grader") -> Scorer:
    from inspect_evals.frontierscience.frontierscience import frontierscience_scorer

    inner: Scorer | None = None

    async def score(state: TaskState, target: Target) -> Score | None:
        nonlocal inner
        if inner is None:
            inner = frontierscience_scorer(model=get_model(role=judge_role, required=True))
        return await inner(state, target)

    return score


@task
def frontierscience_judged(
    format: str | None = None,
    subjects: list[str] | str = [],
    judge_role: str = "grader",
) -> Task:
    from inspect_evals.frontierscience.frontierscience import frontierscience

    base = frontierscience(format=format, subjects=subjects, shuffle=False)
    return task_with(base, scorer=frontierscience_role_scorer(judge_role))
