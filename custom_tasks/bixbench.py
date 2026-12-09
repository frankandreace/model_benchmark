"""BixBench v1.5 (FutureHouse): agentic computational-biology analysis.

205 open-answer questions over 59 data "capsules" (RNA-seq counts, variant
tables, phylogenetics, clinical data...). The model analyses the capsule's
files with bash / Python / R in a sandbox built from FutureHouse's own
analysis environment (custom_tasks/bixbench_env), then submits a short answer.

Grading ports FutureHouse's open-answer graders (bixbench/graders.py,
Apache-2.0) per question `eval_mode`:
  str_verifier    normalised exact match, else partial match, else LLM judge
  range_verifier  numeric value inside (lower, upper); LLM judge when the
                  answer isn't a plain number (upstream always asks the LLM)
  llm_verifier    LLM judge with the upstream prompt
The judge is the model in the `grader` role (--judge). Differences from
upstream: an empty answer never earns a partial match (upstream's
`"" in target` is always true), and a plain-number range answer is checked
arithmetically instead of by the LLM.

Answer leak guard: each capsule zip also holds the executed solution notebook
(CapsuleNotebook-*); only the CapsuleData-* folder is copied into the sandbox.
"""

from __future__ import annotations

import ast
import asyncio
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.agent import AgentSubmit, as_solver, react
from inspect_ai.dataset import Sample, hf_dataset
from inspect_ai.model import get_model
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer, stderr
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import bash, python
from inspect_ai.util import sandbox

DATASET = "futurehouse/BixBench"
REVISION = "f8cc3bdcc6357c88b8c3648306522b9c422dc95a"
ENV_DIR = Path(__file__).parent / "bixbench_env"
CAPSULES = Path("/cache/hf/bixbench-capsules")
DATA_DIR = "/workspace/data"

PROMPT = """You are a computational biologist. The data for this analysis is in {data_dir}.
Use the bash and python tools to inspect and analyse it. R (with DESeq2, clusterProfiler, edgeR-style tooling, tidyverse) is available via `Rscript`; Python has pandas, scipy, statsmodels, scanpy, pydeseq2, gseapy and more. There is no internet access.

Question: {question}

When you have the answer, call submit() with only the answer: a number, term or short phrase, concise and to the point, with no explanation."""

GRADING_PROMPT = """You are given a question, target answer and a predicted answer. Your task is to compare the target answer with the predicted and assess if the predicted answer is correct, incorrect or it refused to answer.
Question: {question}
Target Answer: {target}
Predicted Answer: {predicted}

Important: You must only output one from `correct`, `incorrect` or `refused` between <grade> tags.
Example Output: <grade> correct </grade>
"""

RANGE_GRADING_PROMPT = """You are given a question, target range using the format (lower,upper) and a predicted answer. Your task is to compare the target range with the predicted and assess if the predicted answer falls within the specified range. If it falls within the range, it is correct, otherwise it is incorrect. If the predicted answer cannot be compared to the target range, it is refused to answer.
Question: {question}
Target Range: {target}
Predicted Answer: {predicted}

Important: You must only output one from `correct`, `incorrect` or `refused` between <grade> tags.
Example Output: <grade> correct </grade>
"""


# ---------------------------------------------------------------- dataset

def _sample(r: dict) -> Sample:
    return Sample(
        id=r["question_id"],
        input=PROMPT.format(data_dir=DATA_DIR, question=r["question"]),
        target=str(r["ideal"]),
        metadata={
            "question": r["question"],
            "capsule_uuid": r["capsule_uuid"],
            "data_folder": r["data_folder"],
            "eval_mode": r["eval_mode"],
            "categories": r.get("categories"),
            "short_id": r.get("short_id"),
        },
    )


# ---------------------------------------------------------------- capsules

_locks: dict[str, asyncio.Lock] = {}


def _fetch_capsule(data_folder: str) -> Path:
    """Download the capsule zip once and extract only its CapsuleData-* folder."""
    dest = CAPSULES / data_folder.removesuffix(".zip")
    done = dest / ".complete"
    if done.exists():
        return next(p for p in dest.iterdir() if p.is_dir() and p.name.startswith("CapsuleData-"))
    from huggingface_hub import hf_hub_download

    zpath = hf_hub_download(DATASET, data_folder, repo_type="dataset", revision=REVISION)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with zipfile.ZipFile(zpath) as z:
        members = [m for m in z.namelist() if m.startswith("CapsuleData-")]
        if not members:
            raise RuntimeError(f"{data_folder}: no CapsuleData-* folder in zip")
        z.extractall(dest, members=members)  # CapsuleNotebook-* (the solution) is never extracted
    done.touch()
    return next(p for p in dest.iterdir() if p.is_dir() and p.name.startswith("CapsuleData-"))


@solver
def load_capsule() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        folder = state.metadata["data_folder"]
        lock = _locks.setdefault(folder, asyncio.Lock())
        async with lock:
            local = await asyncio.to_thread(_fetch_capsule, folder)
        conn = await sandbox().connection()
        await sandbox().exec(["mkdir", "-p", DATA_DIR])
        # docker cp streams the folder; sandbox().write_file would base64 it in memory.
        proc = await asyncio.to_thread(
            subprocess.run, ["docker", "cp", f"{local}/.", f"{conn.container}:{DATA_DIR}"],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"docker cp failed: {proc.stderr.strip()}")
        return state

    return solve


# ---------------------------------------------------------------- scoring

def _clean(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]", "", s).lower()


def _parse_grade(text: str) -> bool:
    m = re.search(r"<grade>\s*(.*?)\s*</grade>", text, re.DOTALL)
    return bool(m) and m[1].strip().lower() == "correct"


def _number(s: str) -> float | None:
    try:
        return float(s.strip().replace(",", "").rstrip("%"))
    except ValueError:
        return None


@scorer(metrics=[accuracy(), stderr()])
def bixbench_grader(judge_role: str = "grader"):
    async def ask_judge(template: str, question: str, target: str, predicted: str) -> tuple[bool, str]:
        judge = get_model(role=judge_role, required=True)
        reply = (await judge.generate(template.format(question=question, target=target, predicted=predicted))).completion
        return _parse_grade(reply), reply

    async def score(state: TaskState, target: Target) -> Score:
        predicted = (state.output.completion or "").strip()
        ideal, mode, question = target.text, state.metadata["eval_mode"], state.metadata["question"]
        how, ok, reply = mode, False, ""
        if not predicted:
            how = "empty answer"
        elif mode == "str_verifier":
            if _clean(predicted) == _clean(ideal):
                ok, how = True, "exact match"
            elif _clean(predicted) and _clean(predicted) in _clean(ideal):
                ok, how = True, "partial match"
            else:
                ok, reply = await ask_judge(GRADING_PROMPT, question, ideal, predicted)
                how = "llm judge"
        elif mode == "range_verifier":
            lo, hi = ast.literal_eval(ideal)
            value = _number(predicted)
            if value is not None:
                ok, how = lo <= value <= hi, "numeric range"
            else:
                ok, reply = await ask_judge(RANGE_GRADING_PROMPT, question, ideal, predicted)
                how = "llm judge (range)"
        else:
            ok, reply = await ask_judge(GRADING_PROMPT, question, ideal, predicted)
            how = "llm judge"
        return Score(
            value=CORRECT if ok else INCORRECT,
            answer=predicted,
            explanation=f"{how}; target {ideal}" + (f"; judge: {reply[:200]}" if reply else ""),
            metadata={"eval_mode": mode, "graded_by": how},
        )

    return score


# ---------------------------------------------------------------- task

@task
def bixbench(
    judge_role: str = "grader",
    allow_internet: bool = False,
    tool_timeout: int = 600,
    revision: str = REVISION,
) -> Task:
    dataset = hf_dataset(DATASET, split="train", revision=revision, sample_fields=_sample)
    agent = react(
        prompt=None,
        tools=[bash(timeout=tool_timeout), python(timeout=tool_timeout)],
        submit=AgentSubmit(answer_only=True),
    )
    compose = ENV_DIR / ("compose-internet.yaml" if allow_internet else "compose.yaml")
    return Task(
        dataset=dataset,
        setup=load_capsule(),
        solver=as_solver(agent),
        scorer=bixbench_grader(judge_role),
        sandbox=("docker", str(compose)),
        name="bixbench",
    )
