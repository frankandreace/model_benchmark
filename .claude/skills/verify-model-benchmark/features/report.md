# Report

A user prints one table of the latest successful score per model and
benchmark, from Inspect logs and Harbor jobs, and gets every run in a CSV.

## Sub-features

- `report-table`: markdown pivot of latest successful score per model x benchmark.
- `report-csv`: CSV with score, stderr, metric, samples, status, helper models, tokens, run, log path.
- `report-harbor`: Harbor `result.json` jobs appear next to Inspect logs.
- `report-names`: models show as their `models.yaml` names, not provider strings.
- `report-charts`: `scores.png` and `scores-dark.png` written next to the CSV.

## How to get to it (user POV)

- `docker compose run --rm bench report [--log-dir logs] [--out results/summary.csv]`

## Driving it with drive.sh

Preconditions:

- `logs/verify-$RID/` holds at least one Inspect benchmark and, for `report-harbor`, the Harbor dry run.

- **Table.** Run `$S/drive.sh $RID report -- report --log-dir logs/verify-$RID --out verify-artifacts/$RID/summary.csv`. Exit 0; the table has a `mock` row and one column per driven benchmark.
- **CSV.** Read `verify-artifacts/$RID/summary.csv`. One row per log, `status` `success`, `model` `mock`, and `helpers` naming the judge / user roles for judged benchmarks.
- **Charts.** The transcript ends with `Charts: verify-artifacts/$RID/scores.png, verify-artifacts/$RID/scores-dark.png`. Open both: one row per benchmark (τ²-bench split by domain), one bar per model with a value label, `n=` is distinct samples (ARC-AGI-2 shows tasks' test inputs once, not twice), mock scores sit at 0%.
- **Harbor.** With the Harbor dry run present, the table has a `terminal_bench` column and the CSV row has metric `harbor/mean_reward`.

## Gotchas

- The default `--out` is `results/summary.csv`; pass `--out` into the artifacts so verification never overwrites the user's report.
- The default `--log-dir logs` includes the user's real runs; always scope to `logs/verify-$RID`.
