---
name: verify-model-benchmark
description: Drive the model_benchmark harness (the `bench` CLI in Docker Compose, plus the Inspect log viewer) the way a user does, and capture proof. Use after changing bench/, custom_tasks/, config/, the Dockerfile or docker-compose.yml, or when asked to prove a benchmark runs, scores, resumes or reports correctly.
---

# Verify model_benchmark

The app is a CLI: `docker compose run --rm bench <list|prefetch|run|report>`,
run from the project root. A second surface is the log viewer web UI
(`viewer` service). Every benchmark can be driven for free with the offline
`mock` model, which answers every prompt with a fixed string, so scores are
always ~0. A dry run proves the plumbing (datasets, sandboxes, scorers,
judges, logs, report), not model quality.

All paths below are relative to the project root. Pick a short run id per
verification, e.g. `RID=v$(date +%H%M%S)`, and use it everywhere: logs go to
`logs/verify-$RID/`, proof to `verify-artifacts/$RID/`.

## Launch

There is no server to keep alive. Launch = an up-to-date image:

```bash
docker compose build          # needed after Dockerfile changes; bench/, config/, custom_tasks/ are read live
```

Ready = `doctor.sh` exits 0. `.env` must exist (`cp .env.example .env`); the
mock model needs no keys.

## Doctor

```bash
.claude/skills/verify-model-benchmark/scripts/doctor.sh
```

Read-only. Checks: project root, Docker daemon, image built (prints build
time: older than your Dockerfile edit = rebuild), `.env`, `HF_TOKEN` (WARN
only: without it `hle` and `livecodebench_pro` cannot load their gated
datasets), `bench list` works and `mock` is configured, Docker socket and
Harbor reachable inside the container, leftover Inspect sandboxes.

## Drive

`scripts/drive.sh <run-id> <label> -- <bench args...>` runs one `bench`
command in the container and saves `<label>.cmd`, `<label>.out` (full
stdout+stderr) and `<label>.exit` under `verify-artifacts/<run-id>/`. It
prints the tail and exits with the command's exit code.

```bash
S=.claude/skills/verify-model-benchmark/scripts
$S/drive.sh $RID dry-run -- run -m mock -j mock --user-sim mock -b arc_agi_2 --limit 1 --run-name verify-$RID
$S/drive.sh $RID report  -- report --log-dir logs/verify-$RID --out verify-artifacts/$RID/summary.csv
```

The feature recipes are in [features/README.md](features/README.md). Use the
one that matches what changed; a change to shared code (bench/run.py,
bench/config.py, docker-compose.yml) needs the dry run across several
benchmark kinds, not one.

Isolation: separate `--run-name`s never share logs, so two verifications can
run at once. They do share the Docker daemon and the `hf-cache` volume, and a
user's real run may be going on in the same daemon: never run
`inspect sandbox cleanup` or remove containers you did not start.

## Evidence

Per run, `verify-artifacts/$RID/` holds the command, full transcript and exit
code of every drive, the report CSV, and for the viewer the API response.
Proof standards:

- Drive the real entry point (`docker compose run --rm bench ...`), never
  `python -c` imports of bench internals.
- A benchmark is verified only if its section in the transcript shows the
  score table and `Completed all tasks in 'logs/verify-$RID/<benchmark>' successfully`
  (Harbor: the Trials/Exceptions/Mean table with Exceptions 0), AND
  `bench report` lists it with status `success`. A failing benchmark prints
  `!!! <name> did not finish cleanly`, the others still run, and the command
  exits 1, so exit 1 alone doesn't say which benchmark failed.
- Judge-graded benchmarks under `-j mock` score 0 or NaN because the mock
  judge's reply is unparseable. That is expected; what proves the judge
  wiring is `grader (role)` token usage in the transcript.
- Side effects to check: `.eval` files under `logs/verify-$RID/<benchmark>/`,
  files owned by the project owner (not root) after the command, and for
  `gdpval` a new folder in `gdpval_hf_upload/`.

## Cleanup

```bash
.claude/skills/verify-model-benchmark/scripts/cleanup.sh $RID
```

Lists the run's `.eval` files into the artifacts, deletes
`logs/verify-$RID/` (through the container, since root wrote it), and
removes the viewer container `verify-viewer-$RID` if one was started. Keeps
`verify-artifacts/$RID/`. Inspect and Harbor remove their own sandbox
containers when a run ends normally; after a killed run, report leftover
containers from `doctor.sh` to the user instead of deleting them. Sandbox
images (GDPval, LiveCodeBench Pro judge, Terminal-Bench tasks) stay cached on
purpose.
