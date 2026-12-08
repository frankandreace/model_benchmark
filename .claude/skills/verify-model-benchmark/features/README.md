# model_benchmark verification map

The maintained source for verifying what a user of the harness does. Read
the baseline, then follow the feature file that matches the change.

## Baseline preconditions

- Run from the project root. `docker-compose.yml` mounts it at the same
  absolute path, so a run from any other folder breaks Harbor.
- `scripts/doctor.sh` exits 0.
- A fresh run id `RID`; logs in `logs/verify-$RID/`, proof in `verify-artifacts/$RID/`.
- `config/models.yaml` has the `mock` entry; every recipe uses it for the
  tested model, the judge and the τ²-bench user, so no API key is spent.

## Driving conventions

- Every `bench` command goes through `scripts/drive.sh $RID <label> -- <args>`.
- Pass `--limit 1` (or 2) on dry runs; full datasets take hours.
- Commands are literal. Benchmark names come from `config/benchmarks.yaml`,
  model names from `config/models.yaml`.

## Proof and skip reporting

- Proof = transcript (`.out`) + exit code + `bench report` row with status `success`.
- A benchmark skipped for a missing precondition (no `HF_TOKEN`) is reported
  as skipped with the error line from the transcript, never as verified.
- Report the feature ID and benchmark names with every artifact.

## Features

- [Dry run](./dry-run.md): `bench run` with the mock model across the benchmark kinds.
- [Resume](./resume.md): re-running a `--run-name` keeps finished work.
- [Report](./report.md): `bench report` table and CSV.
- [List and config](./list-and-config.md): `bench list`, adding a model or benchmark entry.
- [Log viewer](./viewer.md): the `viewer` web UI.
