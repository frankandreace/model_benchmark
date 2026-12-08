# Dry run

A user runs benchmarks against models with `bench run`; each benchmark
downloads its dataset, runs the model (in a sandbox for agentic ones), scores
with tests, exact match or a judge, and writes logs under `logs/<run-name>/`.

## Sub-features

- `run-static`: a plain generate-and-score benchmark (`arc_agi_2`).
- `run-judged`: a judge-graded benchmark (`imo_answerbench`, `arxivmath`, `frontierscience`, `hle`, `gdpval`) receives the `--judge` model in its `grader` role.
- `run-usersim`: `tau2` receives `--user-sim` in its `user` role and runs three domain tasks.
- `run-sandbox`: Docker-sandboxed Inspect benchmarks (`gdpval`, `livecodebench_pro`) start sibling containers through the socket.
- `run-harbor`: `terminal_bench` runs through Harbor; with `mock` it uses Harbor's `nop` agent.
- `run-isolation`: one failing benchmark is reported and the others still run.

## How to get to it (user POV)

- `docker compose run --rm bench run -m <models> -b <benchmarks|all> [-j judge] [--user-sim model] [--limit N] [--run-name NAME]`

## Driving it with drive.sh

Preconditions:

- Baseline from the README. `HF_TOKEN` set for `hle` / `livecodebench_pro`, else skip them and say so.
- First `gdpval` run builds a ~10 min sandbox image; first `livecodebench_pro` builds its judge image.

- **Static.** Run `$S/drive.sh $RID static -- run -m mock -b arc_agi_2 --limit 1 --run-name verify-$RID`. Transcript shows `task_score` and `Completed all tasks in 'logs/verify-$RID/arc_agi_2' successfully`.
- **Judged.** Run `$S/drive.sh $RID judged -- run -m mock -j mock -b imo_answerbench,frontierscience --limit 1 --run-name verify-$RID`. Each section header shows `| grader=mock` and the token table shows a `grader (role)` line.
- **User simulator.** Run `$S/drive.sh $RID usersim -- run -m mock --user-sim mock -b tau2 --limit 1 --run-name verify-$RID`. Header shows `| user=mock`; three `.eval` files appear (`tau2-airline`, `tau2-retail`, `tau2-telecom`).
- **Sandbox.** Run `$S/drive.sh $RID sandbox -- run -m mock -j mock -b gdpval --limit 1 --run-name verify-$RID`. Completes successfully; a new folder appears under `gdpval_hf_upload/` owned by the project owner.
- **Harbor.** Run `$S/drive.sh $RID harbor -- run -m mock -b terminal_bench --limit 1 --run-name verify-$RID`. Transcript shows the `$ harbor run ... -a nop` line and a table with `Trials 1`, `Exceptions 0`; `logs/verify-$RID/terminal_bench/mock/result.json` exists.
- **Isolation.** With `HF_TOKEN` unset, run `$S/drive.sh $RID isolation -- run -m mock -j mock -b livecodebench_pro,arc_agi_2 --limit 1 --run-name verify-$RID`. Transcript shows `!!! livecodebench_pro did not finish cleanly` (the gated-dataset error is above it), `arc_agi_2` still completes, and the command exits 1.
- **Proof.** Run `$S/drive.sh $RID report -- report --log-dir logs/verify-$RID --out verify-artifacts/$RID/summary.csv`. Every driven benchmark appears with status `success` (τ²-bench as `tau2:tau2_airline` etc.).

## Gotchas

- `-b all` includes `hle` and `livecodebench_pro`; without `HF_TOKEN` they fail by design.
- Scores are ~0 with `mock`; τ²-bench airline can show 1.0 when the sampled task expects no database change. Not a bug.
- Any failed benchmark makes the whole command exit 1, so exit 1 does not say which; the `!!!` lines do.
- `arc_agi_2` runs every sample twice (pass@2), so the report counts `--limit 1` as `2/2` samples.
- `eval_set` retries a failing task up to 10 times before giving up, so a broken benchmark makes the run slow before it fails.
- A run started from a folder other than the project root mounts the wrong path and Harbor bind-mounts fail.
