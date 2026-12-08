---
name: formal-verify-judge-credit
description: Property check that model_benchmark's own judge-graded scorers give a sample credit only when the judge's reply grants it (math_answer.judged_answer for imo_answerbench/arxivmath, gdpval_judged.gdpval_rubric_judge for gdpval). Use after any change to custom_tasks/math_answer.py or custom_tasks/gdpval_judged.py, to a judge prompt or verdict parsing, or before trusting judge-graded scores.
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

## How it is checked

Tool: [Hypothesis](https://hypothesis.readthedocs.io) property-based testing
(pinned 6.170.33 in the Dockerfile). It runs the **real** scorer functions
with generated judge replies; only the judge model, GDPval's sandbox file
listing and the rubric download are stubbed. Python has no verifier that
covers async code calling models, so this is a bounded check, not a proof:
300 seeded cases per property by default, 5,000 random cases with `--deep`,
plus the explicit edge cases in the test file.

```bash
verification/judge_credit/run.sh                    # full property (~5 s)
verification/judge_credit/run.sh --exclude-known    # same, skipping the open findings' patterns
verification/judge_credit/run.sh --deep             # 5,000 random cases per property (~25 s)
```

The test file is `verification/judge_credit/test_judge_credit.py`. The
oracles `judge_grants` and `expected_gdpval` in it are the property, written
out; change them only when the intended meaning of a verdict changes, never
to make a run pass.

## Current state: two open findings

The full run **fails on the current code** with these two findings. Until
they are fixed, use `--exclude-known` to check a change for new breaks; it
passes on the current code.

- **F1, math judge.** `judged_answer` credits any reply containing the
  letters CORRECT unless it also contains INCORRECT. Credited although they
  don't grant: `NOT CORRECT`, `Not correct`, `Partially correct`,
  `Wrong, but it would be correct if...`, `No. CORRECT answer is 5`,
  `corrected`. Cause: the substring test on `verdict` in `judged_answer`.
- **F2, GDPval judge.** `gdpval_rubric_judge` turns `met` into
  `bool(v.get("met"))`, so the strings `"false"`, `"False"`, `"no"` and `"0"`
  count as met and earn the item's points (a rubric item marked
  `"met": "false"` scores 1.0). Cause: the `met = {...}` line in
  `gdpval_rubric_judge`.

When a finding is fixed: delete its predicate (`known_math_finding` or
`known_gdpval_finding`) and its use in the test, run the full check, and
update this section.

## Reading a result

- **Pass** (`2 passed`): within the cases tried, the scorers credit exactly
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

Covered code, and the state it was last confirmed against (the project has
no git, so the sync marker is the sha256 of each file):

| File | Covered | sha256 (first 16) |
|---|---|---|
| `custom_tasks/math_answer.py` | `judged_answer` (verdict parsing, credit), `JUDGE` prompt | `255afccd4c17a892` |
| `custom_tasks/gdpval_judged.py` | `gdpval_rubric_judge` (verdict mapping, score arithmetic), `_parse`, `JUDGE_PROMPT` | `e742d75f94a707dc` |

Check with `sha256sum custom_tasks/math_answer.py custom_tasks/gdpval_judged.py`.
A different hash means the covered code changed: rerun the check, confirm the
oracles still describe the code's intended behavior, then update the hashes in
this table. Only update a hash after that confirmation. If the project moves
to git, replace the hashes with the commit you confirmed at.

## Not covered

- Scorers from inspect_evals (HLE's `regex_judge`, FrontierScience's graders).
  They are third-party and versioned with the image.
- Whether the judge model judges well. The check assumes the judge's verdict
  is right and checks only that the harness counts it faithfully.
- `arc_agi.py` grid extraction and `task_score`, `bench report` aggregation.
  Both are close candidates for a second property.
- Malformed GDPval judge output beyond a JSON list (that path scores 0 with
  `judge_failed` and is not credit).
