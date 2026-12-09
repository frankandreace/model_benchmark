"""LABBench2 (Edison Scientific / FutureHouse): ~1,900 practical biology research tasks.

Open-answer questions in 15 subsets (literature, figures, tables, databases,
protocols, patents, clinical trials, sequence work, molecular cloning).
Data: Hugging Face `EdisonScientific/labbench2` (gated: accept the terms on
the dataset page, put HF_TOKEN in .env); attached files come from the
public GCS bucket and are cached under /cache/hf/labbench2.

Grading uses the official harness (github.com/EdisonScientific/labbench2,
pinned in the Dockerfile), routed as upstream's HybridEvaluator does:
  seqqa2, cloning            program-graded: upstream validators and cloning
                             simulator check the answer. No judge.
  dbqa2                      judge, upstream recall prompt
  figqa2*, tableqa2*, suppqa2*  judge, upstream exact-match prompt
  everything else            judge, upstream general prompt
The judge is the model in the `grader` role (--judge). Upstream asks for a
structured {rationale, result}; here the same prompt is followed by a request
for that JSON object, and only result == "correct" earns credit.

Input modes (upstream's names):
  inject (default)  text attachments (FASTA, GenBank, CSV...) pasted into the
                    prompt. Questions whose attachments include images or
                    PDFs are skipped: a text-only model can't see them.
  file              images and PDFs are attached as such (multimodal
                    models), text files are pasted as in inject.
The model answers in one turn, without tools, like upstream's default runner.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample, hf_dataset
from inspect_ai.model import ChatMessageUser, ContentDocument, ContentImage, ContentText, get_model
from inspect_ai.scorer import Score, Target, accuracy, scorer, stderr
from inspect_ai.solver import Generate, Solver, TaskState, generate, solver

UPSTREAM = Path("/opt/labbench2")  # official harness, from the Dockerfile
CACHE = Path("/cache/hf/labbench2")
DATASET = "EdisonScientific/labbench2"
PROGRAM_GRADED = ("seqqa2", "cloning")
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}

JSON_REQUEST = """

Reply with only a JSON object of this form:
{"rationale": "<short explanation>", "result": "correct" | "incorrect" | "unsure"}"""


def _upstream():
    """Import the official harness's file helpers and prompts, caching files under /cache/hf."""
    if str(UPSTREAM) not in sys.path:
        sys.path.append(str(UPSTREAM))
    import evals.prompts as prompts
    import evals.utils as utils

    utils.CACHE_DIR = CACHE
    utils.LOCKS_DIR = CACHE / ".locks"
    return utils, prompts


def _is_text(path: Path) -> bool:
    utils, _ = _upstream()
    return utils.is_text_injectable_format(path)


def _params(raw: Any) -> dict:
    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return ast.literal_eval(raw)


def _listing(prefix: str) -> list[str]:
    """File names under a question's GCS prefix (cached), without downloading them."""
    utils, _ = _upstream()
    cache = CACHE / "listings.json"
    known = json.loads(cache.read_text()) if cache.exists() else {}
    if prefix not in known:
        base = prefix.strip("/") + "/"
        known[prefix] = sorted(n[len(base):] for n in utils._list_gcs_objects(utils.GCS_BUCKET, base)
                               if not n.endswith("/") and n[len(base):])
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        tmp.write_text(json.dumps(known))
        tmp.replace(cache)
    return known[prefix]


def _sample(row: dict, mode: str) -> Sample | None:
    """One question, or None when it can't be posed in this mode (upstream's rules)."""
    names: list[str] = []
    if row.get("files"):
        if (row.get("mode") or {}).get(mode) is False:
            return None
        names = _listing(row["files"])
        if not names:
            raise RuntimeError(f"LABBench2 {row['id']}: no files at {row['files']}")
        if mode == "inject" and any(not _is_text(Path(n)) for n in names):
            return None
    return Sample(
        id=f"{row['tag']}_{row['type']}_{row['id']}" if row.get("type") else f"{row['tag']}_{row['id']}",
        input=row["question"],
        target=row["ideal"],
        metadata={
            "id": row["id"], "tag": row["tag"], "type": row.get("type") or "",
            "files": row.get("files") or "", "prompt_suffix": row.get("prompt_suffix") or "",
            "answer_regex": row.get("answer_regex"),
            "validator_params": _params(row.get("validator_params")),
        },
    )


@solver
def pose_question() -> Solver:
    """Download the question's files and build the prompt as upstream's create_case does."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        utils, _ = _upstream()
        md = state.metadata
        text = state.input_text
        content: list = []
        if md["files"]:
            files_path = utils.download_question_files(utils.GCS_BUCKET, md["files"])
            md["files_path"] = str(files_path)
            files = sorted(f for f in files_path.iterdir() if f.is_file())
            injected = [f"## {f.name}\n\n{f.read_text()}" for f in files if _is_text(f)]
            binary = [f for f in files if not _is_text(f)]
            if injected:
                text += "\n\nFiles:\n\n" + "\n\n".join(injected)
            for f in binary:
                if f.suffix.lower() in IMAGE_TYPES:
                    content.append(ContentImage(image=str(f)))
                elif f.suffix.lower() == ".pdf":
                    content.append(ContentDocument(document=str(f), filename=f.name))
            if binary:
                text += ("\n\nAttached files:\n" + "\n".join(f"- {f.name}" for f in binary)
                         + "\n\nUse only the exact base filenames above. Copy them exactly, including case "
                           "and extension. Do not rename them or use full paths.")
        if md["prompt_suffix"]:
            text += "\n\n" + md["prompt_suffix"]
        md["question"] = text
        state.messages = [ChatMessageUser(content=[ContentText(text=text), *content] if content else text)]
        return state

    return solve


def read_result(reply: str) -> str | None:
    """The judge's verdict: the value of the last `"result": "..."` field in its reply
    (correct / incorrect / unsure, any case), or None if there is none."""
    found = re.findall(r'"result"\s*:\s*"\s*(correct|incorrect|unsure)\s*"', reply, re.I)
    return found[-1].lower() if found else None


async def _program_grade(md: dict, output: str) -> tuple[float, str]:
    """Upstream RewardFunctionEvaluator for seqqa2 and cloning."""
    utils, _ = _upstream()
    files_path = Path(md["files_path"]) if md.get("files_path") else None
    if md["tag"] == "cloning":
        from labbench2.cloning.rewards import cloning_reward

        if files_path is None:
            return 0.0, "cloning question without files"
        reference = utils.resolve_file_path(f"{md['id']}_assembled.fa", None)
        if reference is None:
            return 0.0, f"ground truth {md['id']}_assembled.fa not found"
        return await cloning_reward(answer=output, base_dir=files_path, reference_path=reference,
                                    validator_params=md.get("validator_params") or None)

    from labbench2.seqqa2.cds import grader_fasta_lookup
    from labbench2.seqqa2.registry import VALIDATORS

    validator = VALIDATORS.get(md["type"])
    if validator is None:
        return 0.0, f"no validator for type {md['type']}"
    regex = md.get("answer_regex")
    m = re.search(f"<answer>{regex}</answer>", output, re.I) if regex else None
    if m is None:
        return 0.0, f"no answer matching <answer>{regex}</answer>"
    extracted = m.groupdict()
    if "answer" in extracted and validator.answer_param != "answer":
        extracted[validator.answer_param] = extracted.pop("answer")
    kwargs = {**(md.get("validator_params") or {}), **extracted}
    for key, value in list(kwargs.items()):
        if key.endswith("_path") and isinstance(value, str):
            lookup, in_question_dir = grader_fasta_lookup(md["type"], value)
            resolved = utils.resolve_file_path(lookup, files_path if in_question_dir else None)
            if resolved is None:
                return 0.0, f"file not found: {lookup}"
            kwargs[key] = resolved
    value = float(validator.func(**kwargs))
    return value, f"validator {md['type']} {'passed' if value == 1.0 else 'failed'}"


def _judge_prompt(tag: str) -> str:
    _, p = _upstream()
    if tag == "dbqa2":
        return p.STRUCTURED_EVALUATION_PROMPT_DATA_ACCESS_BENCH_RECALL
    if tag.startswith(("figqa2", "tableqa2", "suppqa2")):
        return p.STRUCTURED_EVALUATION_PROMPT_EXACT_MATCH
    return p.STRUCTURED_EVALUATION_PROMPT


@scorer(metrics=[accuracy(), stderr()])
def labbench2_grader(judge_role: str = "grader", attempts: int = 3):
    async def score(state: TaskState, target: Target) -> Score:
        md = state.metadata
        output = state.output.completion
        if not output.strip():
            return Score(value=0.0, answer="", explanation="no output")
        if md["tag"] in PROGRAM_GRADED:
            try:
                value, why = await _program_grade(md, output)
            except Exception as ex:  # upstream counts grader crashes as wrong
                value, why = 0.0, f"grader error: {type(ex).__name__}: {ex}"
            return Score(value=value, answer=output[-2000:], explanation=why, metadata={"grader": "program"})

        prompt = _judge_prompt(md["tag"]).format(
            question=md["question"], correct_answer=target.text, answer=output) + JSON_REQUEST
        judge = get_model(role=judge_role, required=True)
        result, reply = None, ""
        for _ in range(attempts):
            reply = (await judge.generate(prompt)).completion
            if (result := read_result(reply)) is not None:
                break
        return Score(
            value=1.0 if result == "correct" else 0.0,
            answer=output[-2000:],
            explanation=reply,
            metadata={"grader": "judge", "judge_result": result or "unreadable"},
        )

    return score


@task
def labbench2(tags: list[str] | None = None, mode: str = "inject", judge_role: str = "grader") -> Task:
    """tags: subsets to run (default all). mode: inject (text-only models) or file (multimodal)."""
    if mode not in ("inject", "file"):
        raise ValueError("mode must be 'inject' or 'file'")
    rows = hf_dataset(DATASET, name="all", split="train",
                      sample_fields=lambda r: Sample(input="", metadata={"row": r}))
    samples, skipped = [], 0
    for s in rows:
        row = s.metadata["row"]
        if tags and row["tag"] not in tags:
            continue
        if (built := _sample(row, mode)) is None:
            skipped += 1
        else:
            samples.append(built)
    if skipped:
        print(f"LABBench2: {skipped} questions skipped in '{mode}' mode (need images/PDFs or another mode)")
    return Task(dataset=MemoryDataset(samples, name="labbench2"), solver=[pose_question(), generate()],
                scorer=labbench2_grader(judge_role), metadata={"mode": mode, "skipped": skipped})
