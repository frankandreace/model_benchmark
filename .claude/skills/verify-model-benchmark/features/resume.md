# Resume

A user whose run stopped repeats the same command with the same `--run-name`;
finished benchmarks and samples are kept and only unfinished work runs again.

## Sub-features

- `resume-complete`: a finished Inspect benchmark is not re-run.
- `resume-partial`: a larger limit on the same run name runs only the new samples.
- `resume-harbor`: Harbor skips trials that already have a result.

## How to get to it (user POV)

- Re-run `docker compose run --rm bench run ... --run-name <same name>`.

## Driving it with drive.sh

Preconditions:

- `logs/verify-$RID/arc_agi_2/` holds a completed `--limit 1` run (Dry run, static step).

- **Complete.** Run `$S/drive.sh $RID resume -- run -m mock -b arc_agi_2 --limit 1 --run-name verify-$RID`. Transcript shows only `Completed all tasks in 'logs/verify-$RID/arc_agi_2' successfully`, with no score table and no new `.eval` file.
- **Partial.** Run `$S/drive.sh $RID resume2 -- run -m mock -b arc_agi_2 --limit 2 --run-name verify-$RID`. A run happens; the report afterwards shows one arc_agi_2 row with `4/4` samples (2 samples × 2 attempts).
- **Harbor.** After the Dry run Harbor step, rerun it with the same run id. Harbor reports the existing trial instead of a new one.

## Gotchas

- Changing task args or the model entry between runs makes `eval_set` treat it as a different task and run it fresh.
- Resume is per `--run-name`; a different name always starts over.
