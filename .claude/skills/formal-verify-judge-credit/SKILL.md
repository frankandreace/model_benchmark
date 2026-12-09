---
name: formal-verify-judge-credit
description: Property check that model_benchmark's own judge-graded scorers give a sample credit only when the judge's reply grants it (math_answer.judged_answer for imo_answerbench/arxivmath, gdpval_judged.gdpval_rubric_judge for gdpval, bixbench.bixbench_grader for bixbench, labbench2.labbench2_grader for labbench2). Use after any change to custom_tasks/math_answer.py, custom_tasks/gdpval_judged.py, custom_tasks/bixbench.py or custom_tasks/labbench2.py, to a judge prompt or verdict parsing, or before trusting judge-graded scores.
---

# Judge credit check

## The property

**A sample gets credit only when the judge's reply grants it.**

Harm if broken: judge-graded benchmarks report inflated (or deflated) scores
with no visible error, and the model comparison is wrong.

What "grants" means, per scorer:

- `judged_answer` (math): the reply contains the word CORRECT (any case or
  punctuation) and no word that negates or hedges it: INCORRECT, NOT, NO,
  WRONG, PARTIALLY. The scorer must credit exactly those replies.
- `gdpval_rubric_judge`: an item counts only if its `met` is `true`,
  `"true"`, `"True"`, `"yes"` or `1`. Score must equal
  `max(0, points of counted items) / positive points`, inside [0, 1].
  Items the judge skipped and ids not in the rubric count for nothing.
- `bixbench_grader` (judge paths): the judge is asked for `correct`,
  `incorrect` or `refused` between `<grade>` tags; only a `<grade>` whose
  content is exactly `correct` (any case, surrounding spaces) grants credit.
  The non-judge paths (exact/partial string match, numeric range) are plain
  comparisons and are not part of this property.
- `labbench2_grader` (judge-graded subsets, everything except `seqqa2` and
  `cloning`): the judge gets the official prompt and is asked for a JSON
  object with `result` = `correct` / `incorrect` / `unsure`. Credit only when
  the last `"result": "..."` field in the reply is `correct` (any case,
  spaces inside the quotes); otherwise none. The program-graded subsets call
  upstream validators and are not part of this property.

## How it is checked

Tool: [Hypothesis](https://hypothesis.readthedocs.io) property-based testing
(pinned 6.170.33 in the Dockerfile). It runs the **real** scorer functions
with generated judge replies; only the judge model, GDPval's sandbox file
listing and the rubric download are stubbed. Python has no verifier that
covers async code calling models, so this is a bounded check, not a proof:
300 seeded cases per property by default, 5,000 random cases with `--deep`,
plus the explicit edge cases in the test file.

```bash
verification/judge_credit/run.sh          # 300 seeded cases per property (~5 s)
verification/judge_credit/run.sh --deep   # 5,000 random cases per property (~20 s)
```

The test file is `verification/judge_credit/test_judge_credit.py`. The
oracles `judge_grants` and `expected_gdpval` in it are the property, written
out; change them only when the intended meaning of a verdict changes, never
to make a run pass.

## Current state: passing, no open findings

All four properties pass, including `--deep`. The BixBench and LABBench2 properties were added later and passed on their first run; scratch breaks were caught (BixBench: substring test in `_parse_grade`; LABBench2: `read_result` taking the first `result` field instead of the last, falsified by `{"result": "correct"} then {"result": "incorrect"}`). Two findings from the first run
were fixed on branch `fix/judge-credit`; they are kept as explicit
`@example` cases in the test so they can't come back:

- **F1, math judge (fixed).** `judged_answer` used a substring test, so
  `NOT CORRECT`, `Partially correct`, `corrected` etc. earned credit. Now
  `read_verdict` reads whole words, treats INCORRECT/NOT/NO/WRONG/PARTIALLY
  as a denial, and asks the judge again (up to 3 times) only when the reply
  is neither a grant nor a denial; still unclear = no credit, flagged with
  `judge_unclear` in the score metadata.
- **F2, GDPval judge (fixed).** `met` went through `bool()`, so the strings
  `"false"`/`"no"`/`"0"` counted as met. Now `is_met` counts only `true`,
  `1`, and the strings "true"/"yes" (any case).

## Reading a result

- **Pass** (`3 passed`): within the cases tried, the scorers credit exactly
  what the judge grants.
- **Fail**: Hypothesis prints the smallest reply or verdict list it found,
  as `judge replied '...': scorer gave credit, but the reply does not grant it`
  or `rubric points [...], judge said [...]: scorer gave X, judge's verdicts give Y`.
  Feed that exact reply to the scorer in your head: if the scorer's behavior
  is the bug, report it in those words. If the oracle is wrong about what the
  judge meant (a new verdict word, a new JSON shape the prompt now asks for),
  fix the oracle and say so in your reply.
- **Error, not failure** (ImportError, TypeError in the stub): the scorer's
  interface changed (renamed function, new required argument, different
  `get_model` call). Update the stub in the test, not the property.

## Does a change touch the verified code?

Covered code:

| File | Covered |
|---|---|
| `custom_tasks/math_answer.py` | `read_verdict`, `judged_answer` (verdict parsing, credit, retry), `JUDGE` prompt |
| `custom_tasks/gdpval_judged.py` | `is_met`, `gdpval_rubric_judge` (verdict mapping, score arithmetic), `_parse`, `JUDGE_PROMPT` |
| `custom_tasks/bixbench.py` | `_parse_grade`, `bixbench_grader` (judge paths), `GRADING_PROMPT`, `RANGE_GRADING_PROMPT` |
| `custom_tasks/labbench2.py` | `read_result`, `labbench2_grader` (judge paths), `JSON_REQUEST`, `_judge_prompt` routing |

Sync point: the verification was last confirmed at the most recent commit
that changed **this file**. Find it and what changed since:

```bash
SYNC=$(git log -1 --format=%h -- .claude/skills/formal-verify-judge-credit/SKILL.md)
git diff --stat $SYNC -- custom_tasks/math_answer.py custom_tasks/gdpval_judged.py custom_tasks/bixbench.py custom_tasks/labbench2.py
```

Any output means the covered code changed after the last confirmation: rerun
the check and confirm the oracles still describe the intended behavior. Then
commit a change to this file (even just updating the "Current state"
section) together with or after that code, so the sync point moves. Edit this
file only when you have reconfirmed; an unrelated edit would move the sync
point without a check.

## Not covered

- Scorers from inspect_evals (HLE's `regex_judge`, FrontierScience's graders).
  They are third-party and versioned with the image.
- Whether the judge model judges well. The check assumes the judge's verdict
  is right and checks only that the harness counts it faithfully.
- `arc_agi.py` grid extraction and `task_score`, `bench report` aggregation.
  Both are close candidates for a second property.
- Malformed GDPval judge output beyond a JSON list (that path scores 0 with
  `judge_failed` and is not credit).
