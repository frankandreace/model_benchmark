"""Property: a sample gets credit only when the judge's reply grants it.

Runs the REAL scorer code from custom_tasks/ with generated judge replies.
Only the judge model (and, for GDPval, the sandbox file listing and the
rubric download) is replaced by a stub; the parsing and arithmetic under test
are untouched.

Covered scorers:
  custom_tasks/math_answer.py    judged_answer          (imo_answerbench, arxivmath)
  custom_tasks/gdpval_judged.py  gdpval_rubric_judge    (gdpval)

Run: verification/judge_credit/run.sh            (300 cases per property, fixed seed)
     verification/judge_credit/run.sh --deep     (5,000 random cases per property)
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import re
from pathlib import Path

import pytest
from hypothesis import HealthCheck, assume, example, given, settings
from hypothesis import strategies as st
from inspect_ai.model import ModelOutput
from inspect_ai.scorer import CORRECT, Target
from inspect_ai.solver import TaskState

ROOT = Path(__file__).resolve().parents[2]

settings.register_profile("default", max_examples=300, derandomize=True, deadline=None,
                          database=None, suppress_health_check=[HealthCheck.too_slow])
settings.register_profile("deep", max_examples=5000, deadline=None, database=None,
                          suppress_health_check=[HealthCheck.too_slow])
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))

# Open findings (see .claude/skills/formal-verify-judge-credit/SKILL.md).
# With EXCLUDE_KNOWN=1 the generated cases skip exactly these two patterns, so
# a NEW break stays visible while they are unfixed. Remove a predicate when
# its finding is fixed.
EXCLUDE_KNOWN = os.environ.get("EXCLUDE_KNOWN") == "1"


def known_math_finding(reply: str) -> bool:
    # F1: any reply containing the letters CORRECT (but not INCORRECT) is credited.
    up = reply.upper()
    return "CORRECT" in up and "INCORRECT" not in up and not judge_grants(reply)


def known_gdpval_finding(verdicts) -> bool:
    # F2: a non-empty string `met` such as "false" or "no" counts as met.
    return any(isinstance(v["met"], str) and not met_grants(v["met"]) for v in verdicts)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"ct_{name}", ROOT / "custom_tasks" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MATH = _load("math_answer")
GDP = _load("gdpval_judged")


class FakeJudge:
    """Stands in for the model bound to the `grader` role: always sends `reply`."""

    def __init__(self, reply: str):
        self.reply = reply

    async def generate(self, *args, **kwargs):
        return ModelOutput.from_content("judge/stub", self.reply)


def _state(completion: str, metadata: dict | None = None) -> TaskState:
    return TaskState(
        model="mock/model", sample_id=1, epoch=1, input="Problem statement.", messages=[],
        output=ModelOutput.from_content("mock/model", completion), metadata=metadata or {},
    )


# --------------------------------------------------------------------------
# P1  math_answer.judged_answer
# The judge is told: "Reply with exactly one word: CORRECT or INCORRECT."
# Judges don't always comply, so the spec is about meaning, not format:
# a reply grants credit when it contains the word CORRECT (any case, any
# punctuation/markdown around it) and no word that negates or hedges it
# (INCORRECT, NOT, NO, WRONG, PARTIALLY). Anything else is not a grant.
# --------------------------------------------------------------------------

NEGATORS = {"INCORRECT", "NOT", "NO", "WRONG", "PARTIALLY"}


def judge_grants(reply: str) -> bool:
    words = set(re.findall(r"[A-Za-z]+", reply.upper()))
    return "CORRECT" in words and not (words & NEGATORS)


VERDICT_WORDS = ["CORRECT", "INCORRECT", "Correct", "correct", "incorrect", "NOT", "not",
                 "No", "Yes", "is", "The answer is", "partially", "wrong", "corrected",
                 "**", ".", ":", "\n", "Verdict:"]
judge_replies = st.one_of(
    st.lists(st.sampled_from(VERDICT_WORDS), min_size=1, max_size=6).map(" ".join),
    st.text(max_size=40),
)


@given(reply=judge_replies)
@example(reply="CORRECT")
@example(reply="**Correct.**")
@example(reply="INCORRECT")
@example(reply="NOT CORRECT")
@example(reply="Not correct")
def test_math_credit_only_when_judge_grants(reply):
    if EXCLUDE_KNOWN:
        assume(not known_math_finding(reply))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MATH, "get_model", lambda **kw: FakeJudge(reply))
        score = asyncio.run(MATH.judged_answer()(_state("work...\nANSWER: 42"), Target("42")))
    credited = score.value == CORRECT
    assert credited == judge_grants(reply), (
        f"judge replied {reply!r}: scorer gave {'credit' if credited else 'no credit'}, "
        f"but the reply {'grants' if judge_grants(reply) else 'does not grant'} it"
    )


# --------------------------------------------------------------------------
# P2  gdpval_judged.gdpval_rubric_judge
# The judge returns [{"id", "met", "reason"}, ...]. An item counts only when
# the judge's `met` grants it. Granting values: true, "true", "yes", 1.
# Non-granting: false, "false", "no", 0, null, missing item, unknown id.
# Score = max(0, sum of points of granted items) / sum of positive points.
# (Negative items describe mistakes: granted = mistake present = penalty.)
# --------------------------------------------------------------------------

GRANT = [True, "true", "True", "yes", 1]
NO_GRANT = [False, "false", "False", "no", 0, None]


def met_grants(value) -> bool:
    return any(value == g and type(value) is type(g) for g in GRANT)


rubric_items = st.lists(
    st.integers(min_value=-3, max_value=5).filter(lambda p: p != 0), min_size=1, max_size=8
).filter(lambda pts: any(p > 0 for p in pts))


@st.composite
def rubric_and_verdicts(draw):
    points = draw(rubric_items)
    rubric = [{"rubric_item_id": f"item-{i}", "score": p, "criterion": f"criterion {i}"}
              for i, p in enumerate(points)]
    verdicts = []
    for item in rubric:
        if draw(st.booleans()):  # the judge may skip an item
            verdicts.append({"id": item["rubric_item_id"],
                             "met": draw(st.sampled_from(GRANT + NO_GRANT)),
                             "reason": "r"})
    if draw(st.booleans()):  # and may invent one
        verdicts.append({"id": "not-in-rubric", "met": True, "reason": "r"})
    return rubric, verdicts


def expected_gdpval(rubric, verdicts) -> float:
    granted = {v["id"] for v in verdicts if met_grants(v["met"])}
    earned = sum(r["score"] for r in rubric if r["rubric_item_id"] in granted)
    possible = sum(r["score"] for r in rubric if r["score"] > 0)
    return max(0.0, earned) / possible


@given(case=rubric_and_verdicts())
@example(case=([{"rubric_item_id": "a", "score": 2, "criterion": "c"}],
               [{"id": "a", "met": "false", "reason": "r"}]))
def test_gdpval_credit_only_when_judge_grants(case):
    rubric, verdicts = case
    if EXCLUDE_KNOWN:
        assume(not known_gdpval_finding(verdicts))

    async def no_files(*a, **k):
        return "(no files)", []

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(GDP, "_rubrics", lambda: {"task-1": rubric})
        mp.setattr(GDP, "get_model", lambda **kw: FakeJudge(json.dumps(verdicts)))
        mp.setattr(GDP, "_deliverables", no_files)
        scorer = GDP.gdpval_rubric_judge(include_reference_files=False)
        score = asyncio.run(scorer(_state("done", {"task_id": "task-1"}), Target("")))
    want = expected_gdpval(rubric, verdicts)
    assert 0.0 <= score.value <= 1.0
    assert score.value == pytest.approx(want), (
        f"rubric points {[r['score'] for r in rubric]}, judge said "
        f"{[(v['id'], v['met']) for v in verdicts]}: scorer gave {score.value:.3f}, "
        f"judge's verdicts give {want:.3f}"
    )
