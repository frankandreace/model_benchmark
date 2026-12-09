# Report

A user prints one table of the latest successful score per model and
benchmark, from Inspect logs and Harbor jobs, and gets every run in a CSV.

## Sub-features

- `report-table`: markdown pivot of latest successful score per model x benchmark.
- `report-csv`: CSV with score, stderr, metric, samples, status, helper models, tokens, run, log path.
- `report-harbor`: Harbor `result.json` jobs appear next to Inspect logs.
- `report-names`: models show as their `models.yaml` names, not provider strings.
- `report-charts`: `scores.png`, `scores-dark.png`, `usage.png`, `usage-dark.png` written next to the CSV.
- `report-usage`: tokens and timing per question and per run; `per_question.csv`; totals per model.

## How to get to it (user POV)

- `docker compose run --rm bench report [--log-dir logs] [--out results/summary.csv]`

## Driving it with drive.sh

Preconditions:

- `logs/verify-$RID/` holds at least one Inspect benchmark and, for `report-harbor`, the Harbor dry run.

- **Table.** Run `$S/drive.sh $RID report -- report --log-dir logs/verify-$RID --out verify-artifacts/$RID/summary.csv`. Exit 0; the table has a `mock` row and one column per driven benchmark.
- **CSV.** Read `verify-artifacts/$RID/summary.csv`. One row per log, `status` `success`, `model` `mock`, and `helpers` naming the judge / user roles for judged benchmarks.
- **Usage table.** The transcript has a `Tokens and time` table (questions, tokens, median tokens and model time per question, run wall time, retries) and a `Totals per model` table; `verify-artifacts/$RID/per_question.csv` has one row per question.
- **Charts.** The transcript ends with `Charts:` listing `scores.png`, `scores-dark.png`, `usage.png`, `usage-dark.png` under `verify-artifacts/$RID/`. Open the score charts: one row per benchmark (τ²-bench split by domain), one bar per model with a value label, `n=` is distinct samples (ARC-AGI-2 shows tasks' test inputs once, not twice), mock scores sit at 0%.
- **Usage accuracy.** Run `verification/timing/run.sh`. It starts a fake model server with a known delay inside the container, runs `arc_agi_2` and `imo_answerbench` against it, builds the report and checks every question: model time = calls x delay (judge and queueing excluded), tokens exact, judge tokens separate, wall >= working >= model. Ends with `PASS: 0 failed checks`; artifacts in `verify-artifacts/timing-<time>/`.
- **Harbor.** With the Harbor dry run present, the table has a `terminal_bench` column and the CSV row has metric `harbor/mean_reward`.

## Gotchas

- The default `--out` is `results/summary.csv`; pass `--out` into the artifacts so verification never overwrites the user's report.
- The default `--log-dir logs` includes the user's real runs; always scope to `logs/verify-$RID`.
