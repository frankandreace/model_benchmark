"""Property: a sample gets credit only when the judge's reply grants it.

Runs the REAL scorer code from custom_tasks/ with generated judge replies.
Only the judge model (and, for GDPval, the sandbox file listing and the
rubric download) is replaced by a stub; the parsing and arithmetic under test
are untouched.

Covered scorers:
  custom_tasks/math_answer.py    judged_answer          (imo_answerbench, arxivmath)
  custom_tasks/gdpval_judged.py  gdpval_rubric_judge    (gdpval)
  custom_tasks/bixbench.py       bixbench_grader        (bixbench, judge paths)
  custom_tasks/labbench2.py      labbench2_grader       (labbench2, judge-graded subsets)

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
from hypothesis import HealthCheck, example, given, settings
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


# --------------------------------------------------------------------------
# P3  bixbench.bixbench_grader (llm_verifier questions, and str_verifier
# answers that neither match nor partially match, both go to the judge)
# The judge is told to answer `correct`, `incorrect` or `refused` between
# <grade> tags; only <grade> correct </grade> grants credit.
# --------------------------------------------------------------------------

BIX = _load("bixbench")


def bix_grants(reply: str) -> bool:
    m = re.search(r"<grade>\s*(.*?)\s*</grade>", reply, re.DOTALL)
    return bool(m) and m[1].strip().lower() == "correct"


GRADE_PARTS = ["<grade>", "</grade>", "correct", "incorrect", "refused", "Correct", "not", " ", "\n"]
bix_replies = st.one_of(
    st.lists(st.sampled_from(GRADE_PARTS), min_size=1, max_size=7).map("".join),
    st.text(max_size=40),
)


@given(reply=bix_replies)
@example(reply="<grade> correct </grade>")
@example(reply="<grade>incorrect</grade>")
@example(reply="correct")
@example(reply="<grade> not correct </grade>")
@example(reply="<grade>refused</grade>")
def test_bixbench_credit_only_when_judge_grants(reply):
    state = TaskState(
        model="mock/model", sample_id=1, epoch=1, input="prompt", messages=[],
        output=ModelOutput.from_content("mock/model", "some answer"),
        metadata={"eval_mode": "llm_verifier", "question": "Q?"},
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(BIX, "get_model", lambda **kw: FakeJudge(reply))
        score = asyncio.run(BIX.bixbench_grader()(state, Target("a different answer")))
    credited = score.value == CORRECT
    assert credited == bix_grants(reply), (
        f"judge replied {reply!r}: scorer gave {'credit' if credited else 'no credit'}, "
        f"but the reply {'grants' if bix_grants(reply) else 'does not grant'} it"
    )


# --------------------------------------------------------------------------
# P4  labbench2.labbench2_grader (every subset except seqqa2 / cloning)
# The judge gets the official LABBench2 prompt and is asked for a JSON object
# {"rationale": ..., "result": "correct" | "incorrect" | "unsure"}. Credit
# only when the last `result` field in the reply is "correct" (any case,
# spaces inside the quotes allowed); unsure, incorrect, or no field: none.
# --------------------------------------------------------------------------

LB2 = _load("labbench2")


def lb2_grants(reply: str) -> bool:
    """Spec, written without regexes: scan for the last `"result"` key followed by ':' and a quoted value."""
    pos, verdict = 0, None
    while (i := reply.find('"result"', pos)) != -1:
        pos = i + 1
        rest = reply[i + len('"result"'):].lstrip()
        if not rest.startswith(":"):
            continue
        rest = rest[1:].lstrip()
        if not rest.startswith('"') or '"' not in rest[1:]:
            continue
        value = rest[1:rest.index('"', 1)].strip().lower()
        if value in ("correct", "incorrect", "unsure"):
            verdict = value
    return verdict == "correct"


RESULT_PARTS = ['{', '}', '"result"', '"rationale"', ':', ' ', '"correct"', '"incorrect"', '"unsure"',
                '"Correct"', '" correct "', 'correct', ',', '"x"', '\n', '```json']
lb2_replies = st.one_of(
    st.lists(st.sampled_from(RESULT_PARTS), min_size=1, max_size=10).map("".join),
    st.text(max_size=40),
)


@given(reply=lb2_replies)
@example(reply='{"rationale": "same value", "result": "correct"}')
@example(reply='{"rationale": "close", "result": "unsure"}')
@example(reply='{"result": "correct"} then {"result": "incorrect"}')
@example(reply='The submitted answer is correct.')
@example(reply='{"rationale": "the \\"result\\": \\"correct\\" claim is wrong", "result": "incorrect"}')
def test_labbench2_credit_only_when_judge_grants(reply):
    state = TaskState(
        model="mock/model", sample_id=1, epoch=1, input="prompt", messages=[],
        output=ModelOutput.from_content("mock/model", "some answer"),
        metadata={"tag": "litqa3", "type": "", "question": "Q?"},
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(LB2, "get_model", lambda **kw: FakeJudge(reply))
        score = asyncio.run(LB2.labbench2_grader()(state, Target("expected answer")))
    credited = score.value == 1.0
    assert credited == lb2_grants(reply), (
        f"judge replied {reply!r}: scorer gave {'credit' if credited else 'no credit'}, "
        f"but the reply {'grants' if lb2_grants(reply) else 'does not grant'} it"
    )
