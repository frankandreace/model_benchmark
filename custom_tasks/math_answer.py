"""Hard short-answer math, all public and run locally (FrontierMath replacement).

source="imo_answerbench"        IMO-AnswerBench v2 (Google DeepMind): 400 olympiad
                                problems with short answers, CC-BY 4.0.
source="MathArena/<dataset>"    Any MathArena answer dataset on Hugging Face, e.g.
                                MathArena/arxivmath-0826 (research-level questions
                                from recent arXiv papers, a new set every few
                                months) or MathArena/hmmt_feb_2026.

Answers are LaTeX expressions (fractions, radicals, sets...), so a judge
model in the `grader` role decides whether the final answer is equivalent to
the reference, the same approach IMO-AnswerBench and MathArena use for
non-integer answers.
"""

from __future__ import annotations

import csv
import io
import re
import urllib.request

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample, hf_dataset
from inspect_ai.model import get_model
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState, generate, system_message

IMO_ANSWERBENCH = (
    "https://raw.githubusercontent.com/google-deepmind/superhuman/{rev}/imobench/answerbench_v2.csv"
)

SYSTEM = (
    "Solve the problem. Reason as long as you need, then give the final answer "
    "on the last line as: ANSWER: <answer> (LaTeX allowed)."
)

JUDGE = """Decide whether a student's final answer to a math problem is mathematically equivalent to the reference answer.
Ignore formatting differences (LaTeX vs plain text, order of set elements, equivalent forms such as 1/2 vs 0.5 vs \\frac{{1}}{{2}}).
Only the final answer matters, not the reasoning. If the student gives several different final answers, it is incorrect.

Problem:
{problem}

Reference answer: {reference}

Student's response (final part):
{response}

Reply with exactly one word: CORRECT or INCORRECT."""


def _imo_answerbench(revision: str) -> MemoryDataset:
    with urllib.request.urlopen(IMO_ANSWERBENCH.format(rev=revision), timeout=120) as r:
        rows = list(csv.DictReader(io.StringIO(r.read().decode("utf-8"))))
    return MemoryDataset(
        [
            Sample(
                id=row["Problem ID"],
                input=row["Problem"],
                target=row["Short Answer"],
                metadata={"category": row["Category"], "source": row["Source"]},
            )
            for row in rows
        ],
        name="imo-answerbench-v2",
    )


def _matharena(path: str, revision: str):
    return hf_dataset(
        path,
        split="train",
        revision=revision,
        sample_fields=lambda r: Sample(
            id=str(r["problem_idx"]),
            input=r["problem"],
            target=str(r["answer"]),
            metadata={k: str(r[k]) for k in ("source", "title", "problem_type") if k in r},
        ),
    )


NEGATORS = {"INCORRECT", "NOT", "NO", "WRONG", "PARTIALLY"}


def read_verdict(reply: str) -> bool | None:
    """True if the judge's reply grants credit, False if it denies it, None if unclear.

    Word-based, not substring-based: "NOT CORRECT", "Partially correct" and
    "corrected" must not count as CORRECT.
    """
    words = set(re.findall(r"[A-Za-z]+", reply.upper()))
    if words & NEGATORS:
        return False
    if "CORRECT" in words:
        return True
    return None


@scorer(metrics=[accuracy(), stderr()])
def judged_answer(judge_role: str = "grader", tail_chars: int = 4000):
    async def score(state: TaskState, target: Target) -> Score:
        response = state.output.completion or ""
        if not response.strip():
            return Score(value=INCORRECT, answer="", explanation="empty response")
        m = re.findall(r"ANSWER:\s*(.+)", response)
        extracted = m[-1].strip() if m else None
        judge = get_model(role=judge_role, required=True)
        reply, granted = "", None
        for _ in range(3):  # ask again only when the reply is neither a grant nor a denial
            reply = (await judge.generate(JUDGE.format(
                problem=state.input_text,
                reference=target.text,
                response=response[-tail_chars:],
            ))).completion.strip()
            granted = read_verdict(reply)
            if granted is not None:
                break
        return Score(
            value=CORRECT if granted else INCORRECT,
            answer=extracted,
            explanation=reply[:200] if granted is not None else f"no clear verdict after 3 tries: {reply[:200]}",
            metadata={"judge_unclear": granted is None},
        )

    return score


@task
def math_answer(source: str = "imo_answerbench", revision: str = "main", judge_role: str = "grader") -> Task:
    if source == "imo_answerbench":
        dataset = _imo_answerbench(revision)
    elif source.startswith("MathArena/"):
        dataset = _matharena(source, revision)
    else:
        raise ValueError(f"Unknown source '{source}'")
    return Task(
        dataset=dataset,
        solver=[system_message(SYSTEM), generate()],
        scorer=judged_answer(judge_role),
        name=f"math_{source.split('/')[-1]}",
    )
