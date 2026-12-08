"""GDPval with a pluggable LLM judge.

inspect_evals' GDPval only collects deliverables; official grading is a
pairwise comparison against human experts run on OpenAI's servers. Each GDPval
task also ships an expert-written rubric (`rubric_json`: criteria worth N
points). This task keeps the inspect_evals solver/sandbox untouched and adds
a scorer that converts the deliverable files to text (markitdown) and asks the
model bound to the `grader` role which criteria are met.

Score per task = points earned / points available (0..1).
This is a rubric score, not the official win-rate vs. human experts, so
compare models with each other, not with OpenAI's leaderboard.
"""

from __future__ import annotations

import base64
import io
import json
import re
import urllib.parse
import urllib.request
from functools import cache
from pathlib import Path
from typing import Any

from inspect_ai import Task, task
from inspect_ai.model import ChatMessageUser, ContentImage, ContentText, get_model
from inspect_ai.scorer import Score, Target, mean, scorer, stderr
from inspect_ai.solver import TaskState
from inspect_ai.util import sandbox

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
CACHE = Path("/cache/hf/gdpval_reference_text")

JUDGE_PROMPT = """You are grading a professional work deliverable against an expert rubric.

## Task given to the worker
{task}

## Reference (input) files the worker was given
{references}

## Worker's final message
{answer}

## Worker's deliverable files (converted to text; spreadsheets as tables)
{deliverables}

## Rubric
{rubric}

For EVERY rubric item decide whether the deliverable satisfies the criterion.
Be strict: if a criterion cannot be verified from the deliverable, it is not met.
Negative-point items describe mistakes: mark them met=true if the mistake IS present.

Reply with only a JSON array, one object per rubric item, in rubric order:
[{{"id": "<rubric_item_id>", "met": true|false, "reason": "<one sentence>"}}]"""


@cache
def _rubrics() -> dict[str, list[dict[str, Any]]]:
    from datasets import load_dataset

    ds = load_dataset("openai/gdpval", split="train")
    return {r["task_id"]: json.loads(r["rubric_json"]) for r in ds}


def _to_text(name: str, data: bytes, max_chars: int) -> str:
    suffix = Path(name).suffix.lower()
    if suffix in {".txt", ".md", ".csv", ".json", ".py", ".html", ".xml", ".tex"}:
        text = data.decode("utf-8", errors="replace")
    else:
        try:
            from markitdown import MarkItDown

            text = MarkItDown().convert_stream(io.BytesIO(data), file_extension=suffix).text_content
        except Exception as ex:
            text = f"[could not convert {suffix} file: {ex}]"
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n[... truncated, {len(text) - max_chars} more chars]"
    return text


def _reference_text(urls: list[str], max_chars: int) -> str:
    parts = []
    for url in urls:
        name = url.rsplit("/", 1)[-1]
        cached = CACHE / re.sub(r"[^\w.-]", "_", url[-150:])
        if cached.exists():
            text = cached.read_text()
        else:
            # Some file names contain spaces; escape them, keep existing %-escapes.
            safe_url = urllib.parse.quote(url, safe=":/%?=&#@+")
            with urllib.request.urlopen(safe_url, timeout=120) as r:
                text = _to_text(name, r.read(), max_chars)
            CACHE.mkdir(parents=True, exist_ok=True)
            cached.write_text(text)
        parts.append(f"### {urllib.parse.unquote(name)}\n{text}")
    return "\n\n".join(parts) or "(none)"


async def _deliverables(max_chars: int, max_images: int) -> tuple[str, list[ContentImage]]:
    sb = sandbox()
    found = await sb.exec(["find", "deliverable_files", "-type", "f", "-print0"], timeout=120)
    if not found.success or not found.stdout:
        return "(no files in deliverable_files/)", []
    texts, images = [], []
    for path in [p for p in found.stdout.split("\0") if p.strip()]:
        raw = await sb.exec(["base64", "-w", "0", path], timeout=120)
        if not raw.success:
            continue
        data = base64.b64decode(raw.stdout)
        suffix = Path(path).suffix.lower()
        if suffix in IMAGE_EXT:
            if len(images) < max_images:
                mime = "jpeg" if suffix == ".jpg" else suffix[1:]
                images.append(ContentImage(image=f"data:image/{mime};base64,{raw.stdout}"))
                texts.append(f"### {path}\n[image attached below]")
            continue
        texts.append(f"### {path}\n{_to_text(path, data, max_chars)}")
    return "\n\n".join(texts), images


def _parse(text: str) -> list[dict[str, Any]] | None:
    match = re.search(r"\[.*\]", text, re.S)
    if not match:
        return None
    try:
        out = json.loads(match.group(0))
        return out if isinstance(out, list) else None
    except json.JSONDecodeError:
        return None


def is_met(value: Any) -> bool:
    """Whether a judge's `met` value says the criterion is met.

    Only explicit yeses count. bool() is wrong here: judges sometimes write
    "false" or "no" as strings, and any non-empty string is truthy.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == 1
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes"}
    return False


@scorer(metrics=[mean(), stderr()])
def gdpval_rubric_judge(
    judge_role: str = "grader",
    include_reference_files: bool = True,
    max_chars: int = 60_000,
    max_images: int = 8,
    attempts: int = 3,
):
    async def score(state: TaskState, target: Target) -> Score:
        answer = state.output.completion if state.output else ""
        rubric = _rubrics().get(state.metadata["task_id"], [])
        if not rubric:
            return Score(value=0, answer=answer, explanation="no rubric for this task")

        deliverables, images = await _deliverables(max_chars, max_images)
        references = (
            _reference_text(state.metadata.get("reference_file_urls") or [], max_chars // 2)
            if include_reference_files
            else "(not shown)"
        )
        rubric_txt = "\n".join(
            f"- id={r['rubric_item_id']} [{r['score']:+} pts] {r['criterion']}" for r in rubric
        )
        prompt = JUDGE_PROMPT.format(
            task=state.input_text,
            references=references,
            answer=answer or "(empty)",
            deliverables=deliverables,
            rubric=rubric_txt,
        )
        judge = get_model(role=judge_role, required=True)
        message = ChatMessageUser(content=[ContentText(text=prompt), *images])

        verdicts, raw = None, ""
        for _ in range(attempts):
            raw = (await judge.generate([message])).completion
            if verdicts := _parse(raw):
                break
        if not verdicts:
            return Score(value=0, answer=answer, explanation=f"unparseable judge reply: {raw[:500]}",
                         metadata={"judge_failed": True})

        met = {str(v.get("id")): is_met(v.get("met")) for v in verdicts if isinstance(v, dict)}
        possible = sum(r["score"] for r in rubric if r["score"] > 0)
        earned = sum(r["score"] for r in rubric if met.get(r["rubric_item_id"]))
        value = max(0.0, earned) / possible if possible else 0.0
        return Score(
            value=value,
            answer=answer,
            explanation="\n".join(
                f"{'✔' if is_met(v.get('met')) else '✘'} {v.get('id')}: {v.get('reason', '')}"
                for v in verdicts if isinstance(v, dict)
            ),
            metadata={"earned": earned, "possible": possible,
                      "unjudged_items": len([r for r in rubric if r["rubric_item_id"] not in met])},
        )

    return score


@task
def gdpval_judged(
    judge_role: str = "grader",
    include_reference_files: bool = True,
    max_chars: int = 60_000,
    shuffle: bool = False,
    upload_to_hf: bool = False,
) -> Task:
    from inspect_evals.gdpval.gdpval import gdpval

    return gdpval(
        scorer=gdpval_rubric_judge(
            judge_role=judge_role,
            include_reference_files=include_reference_files,
            max_chars=max_chars,
        ),
        shuffle=shuffle,
        upload_to_hf=upload_to_hf,
    )
