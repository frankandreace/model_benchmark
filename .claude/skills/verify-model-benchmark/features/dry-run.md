# Dry run

A user runs benchmarks against models with `bench run`; each benchmark
downloads its dataset, runs the model (in a sandbox for agentic ones), scores
with tests, exact match or a judge, and writes logs under `logs/<run-name>/`.

## Sub-features

- `run-static`: a plain generate-and-score benchmark (`arc_agi_2`).
- `run-judged`: a judge-graded benchmark (`imo_answerbench`, `arxivmath`, `frontierscience`, `hle`, `gdpval`) receives the `--judge` model in its `grader` role.
- `run-usersim`: `tau2` receives `--user-sim` in its `user` role and runs three domain tasks.
- `run-sandbox`: Docker-sandboxed Inspect benchmarks (`gdpval`, `livecodebench_pro`, `bixbench`) start sibling containers through the socket.
- `run-multitask`: `lab_bench` runs its 8 subtasks as separate logs.
- `run-harbor`: `terminal_bench` runs through Harbor; with `mock` it uses Harbor's `nop` agent.
- `run-isolation`: one failing benchmark is reported and the others still run.
- `run-ranking`: `proteingym` / `bindinggym` rank 50 variants per assay, scored by Spearman's rho.
- `run-labbench2`: `labbench2` (gated) routes `seqqa2`/`cloning` to the official validators and the rest to the judge.
- `run-deterministic`: `--deterministic` keeps only program-graded benchmarks; `labbench2` runs as `labbench2-deterministic`.
- `run-sample`: `--sample N --seed S` runs N random samples per task; same seed, same samples (Terminal-Bench: N random tasks).

## How to get to it (user POV)

- `docker compose run --rm bench run -m <models> -b <benchmarks|all> [-j judge] [--user-sim model] [--limit N] [--run-name NAME]`
- `docker compose run --rm bench run -m <models> --deterministic [--sample N --seed S]`
- `docker compose run --rm bench run -m <models> --bench <name> --sample N --seed S`

## Driving it with drive.sh

Preconditions:

- Baseline from the README. `HF_TOKEN` set for `hle` / `livecodebench_pro`, else skip them and say so.
- First `gdpval` run builds a ~10 min sandbox image; first `livecodebench_pro` builds its judge image; `bixbench` needs its environment image (`docker compose -f custom_tasks/bixbench_env/compose.yaml build`, long) and downloads each capsule on first use.

- **Static.** Run `$S/drive.sh $RID static -- run -m mock -b arc_agi_2 --limit 1 --run-name verify-$RID`. Transcript shows `task_score` and `Completed all tasks in 'logs/verify-$RID/arc_agi_2' successfully`.
- **Judged.** Run `$S/drive.sh $RID judged -- run -m mock -j mock -b imo_answerbench,frontierscience --limit 1 --run-name verify-$RID`. Each section header shows `| grader=mock` and the token table shows a `grader (role)` line.
- **User simulator.** Run `$S/drive.sh $RID usersim -- run -m mock --user-sim mock -b tau2 --limit 1 --run-name verify-$RID`. Header shows `| user=mock`; three `.eval` files appear (`tau2-airline`, `tau2-retail`, `tau2-telecom`).
- **Sandbox.** Run `$S/drive.sh $RID sandbox -- run -m mock -j mock -b gdpval --limit 1 --run-name verify-$RID`. Completes successfully; a new folder appears under `gdpval_hf_upload/` owned by the project owner.
- **Multi-task.** Run `$S/drive.sh $RID labbench -- run -m mock -b lab_bench --limit 1 --run-name verify-$RID`. Eight `.eval` files appear (`lab-bench-litqa` ... `lab-bench-cloning-scenarios`) and the run completes.
- **BixBench.** Run `$S/drive.sh $RID bix -- run -m mock -j mock -b bixbench --limit 1 --run-name verify-$RID`. Completes; the sample transcript shows `/workspace/data` holding only the capsule's data files, never a `CapsuleNotebook` or `.ipynb`.
- **Harbor.** Run `$S/drive.sh $RID harbor -- run -m mock -b terminal_bench --limit 1 --run-name verify-$RID`. Transcript shows the `$ harbor run ... -a nop` line and a table with `Trials 1`, `Exceptions 0`; `logs/verify-$RID/terminal_bench/mock/result.json` exists.
- **Isolation.** With `HF_TOKEN` unset, run `$S/drive.sh $RID isolation -- run -m mock -j mock -b livecodebench_pro,arc_agi_2 --limit 1 --run-name verify-$RID`. Transcript shows `!!! livecodebench_pro did not finish cleanly` (the gated-dataset error is above it), `arc_agi_2` still completes, and the command exits 1.
- **Variant ranking.** Run `$S/drive.sh $RID gym -- run -m mock --bench proteingym,bindinggym --sample 3 --seed 1 --run-name verify-$RID`. Headers show `| 3 random samples, seed 1`; both complete with `spearman_scorer mean 0.000` (mock gives no ranking). Then `docker compose run --rm -T --entrypoint bash bench -c "PYTHONPATH=. python verification/bio/check_variant_ranking.py logs/verify-$RID"`: every assay shows `perfect=1.000 reversed=-1.000`, and both benchmarks print `seed1 twice equal: True | seed2 differs: True`.
- **LABBench2 graders.** Without `HF_TOKEN` the question set can't load, but `docker compose run --rm -T --entrypoint bash bench -c "PYTHONPATH=. python verification/bio/check_labbench2_graders.py"` drives the graders on public files: the official correct Gibson example scores 1, a real cloning question scores 0 for no `<protocol>` and for a naive protocol, `gc_content` scores 1 / 0, judge verdict parsing, inject-mode prompt. Ends `ALL OK`. With `HF_TOKEN`: `run -m mock -j mock -b labbench2 --sample 5 --run-name verify-$RID` completes.
- **Deterministic + sample.** Run `$S/drive.sh $RID det -- run -m mock --deterministic --sample 2 --seed 3 --run-name verify-$RID`. Transcript starts with `--deterministic: skipping judge / simulated-user benchmarks: arxivmath, bixbench, frontierscience, gdpval, hle, imo_answerbench, tau2`; every header shows `2 random samples, seed 3`; Harbor prints `terminal_bench: 2 random tasks (seed 3): ...` and one `-i <task>` per task. The report lists 2 questions for each benchmark. Without `HF_TOKEN`, `labbench2-deterministic` and `livecodebench_pro` fail with the gated-dataset error.
- **Proof.** Run `$S/drive.sh $RID report -- report --log-dir logs/verify-$RID --out verify-artifacts/$RID/summary.csv`. Every driven benchmark appears with status `success` (τ²-bench as `tau2:tau2_airline` etc.).

## Gotchas

- `-b all` includes `hle`, `livecodebench_pro` and `labbench2`; without `HF_TOKEN` they fail by design.
- `--deterministic` across all benchmarks pulls every program-graded dataset and starts Terminal-Bench containers: watch free memory on a laptop.
- Scores are ~0 with `mock`; τ²-bench airline can show 1.0 when the sampled task expects no database change. Not a bug.
- Any failed benchmark makes the whole command exit 1, so exit 1 does not say which; the `!!!` lines do.
- `arc_agi_2` runs every sample twice (pass@2), so the report counts `--limit 1` as `2/2` samples.
- `eval_set` retries a failing task up to 10 times before giving up, so a broken benchmark makes the run slow before it fails.
- A run started from a folder other than the project root mounts the wrong path and Harbor bind-mounts fail.
