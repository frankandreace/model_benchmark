# List and config

A user sees which models and benchmarks are configured and which ready-made
inspect_evals tasks exist, and plugs in new ones by editing YAML.

## Sub-features

- `list`: prints configured models, configured benchmarks with their helper roles, and all installed inspect_evals tasks.
- `add-model`: a new `models.yaml` entry is usable by name with `-m` / `-j`.
- `add-benchmark`: a new `benchmarks.yaml` entry naming an inspect_evals task runs with `-b`.
- `bad-name`: an unknown model or benchmark name fails with the list of valid names.

## How to get to it (user POV)

- `docker compose run --rm bench list`
- Edit `config/models.yaml` / `config/benchmarks.yaml` (no rebuild).

## Driving it with drive.sh

Preconditions:

- Baseline. Back up the two config files before editing; restore them in cleanup.

- **List.** Run `$S/drive.sh $RID list -- list`. Output has `Models`, `Benchmarks` with `roles:` for judged ones, and `inspect_evals <version>: <n> tasks`.
- **Add benchmark.** Append `  gsm8k_check: {task: inspect_evals/gsm8k}` under `benchmarks:` and run `$S/drive.sh $RID addbench -- run -m mock -b gsm8k_check --limit 1 --run-name verify-$RID`. Completes successfully.
- **Bad name.** Run `$S/drive.sh $RID badname -- run -m nosuch -b arc_agi_2`. Non-zero exit and `Unknown model 'nosuch'. Configured: [...]`.
- **Restore.** Put the backed-up config files back and rerun `list`; the temporary entry is gone.

## Gotchas

- YAML indentation under `benchmarks:` is two spaces; a mis-indented entry is silently a different key.
- A model whose `api_key_env` is unset fails at start with `needs $VAR`, before any benchmark runs.
