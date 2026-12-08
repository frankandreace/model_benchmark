# model_benchmark: reference

For the quick start, see the [README](../README.md).

A Docker setup that runs frontier benchmarks against any model API, with any
model API as the judge (and as the simulated user where a benchmark needs one).

Built on [Inspect AI](https://inspect.aisi.org.uk/) and
[inspect_evals](https://ukgovernmentbeis.github.io/inspect_evals/) (benchmark
code, datasets, sandboxes), plus [Harbor](https://github.com/harbor-framework/harbor),
Terminal-Bench's official harness.

| Name in config | Benchmark | How it's scored | Helper model |
|---|---|---|---|
| `hle` | Humanity's Last Exam (2,500 Q) | judge checks the final answer vs. the reference (official method) | judge |
| `frontierscience` | FrontierScience (100 olympiad + 60 research) | judge: answer match / 10-pt rubric | judge |
| `imo_answerbench` | IMO-AnswerBench v2 (400 olympiad problems) | judge checks answer equivalence | judge |
| `arxivmath` | MathArena ArXivMath (research-level, from recent arXiv papers) | judge checks answer equivalence | judge |
| `arc_agi_2` | ARC-AGI-2 public eval (120 tasks) | exact grid match, pass@2, per-task average (ARC Prize rules) | – |
| `livecodebench_pro` | LiveCodeBench Pro (C++ competitive programming) | hidden tests in a local judge container | – |
| `tau2` | τ²-bench airline / retail / telecom | final database state | simulated user |
| `terminal_bench` | Terminal-Bench 2.0 (via Harbor, Terminus-2 agent) | tests inside each task container | – |
| `gdpval` | GDPval gold set (220 tasks) | judge grades files against the task's expert rubric | judge |

Everything here runs on your own machine. Benchmarks that only their owners
can run were left out and replaced:

- **FrontierMath** (Epoch AI keeps 326 of 338 problems private) → `imo_answerbench`
  for breadth and `arxivmath` for research-level difficulty.
- **ARC-AGI-3** (runs on ARC Prize's servers with their API key) → `arc_agi_2`,
  the public ARC-AGI-2 evaluation set.
- **GDPval's official score** (OpenAI grades pairwise on its servers) → the
  `gdpval` entry grades locally against each task's published rubric.

`arxivmath` gets a new set every few months on <https://huggingface.co/MathArena>.
Point its `source` at the newest one: problems published after a model's
training cutoff can't have leaked into its training data.

## Layout

```
config/models.yaml       every endpoint: models under test, judges, user simulators
config/benchmarks.yaml   benchmark registry (task, args, run options, helper roles)
custom_tasks/            your own tasks: GDPval judge, FrontierScience judge, ARC-AGI
bench/                   runner: list / prefetch / run / report
logs/<run>/<benchmark>/  Inspect logs and Harbor job folders
results/                 written by `report`: summary.csv, scores.png, scores-dark.png
gdpval_hf_upload/        GDPval deliverables, ready for OpenAI's official grader
```

`bench/`, `config/` and `custom_tasks/` are read from the project folder, so
editing them needs no rebuild.

## Setup

Run all commands from this folder. Compose mounts it into the container at the
same absolute path, because Harbor bind-mounts paths into the task containers
and the host daemon resolves them on the host.

```bash
cp .env.example .env        # then fill in API keys + HF_TOKEN
```

```bash
docker compose build
```

Two datasets are gated on Hugging Face. With the account that owns
`HF_TOKEN`, request access to both: <https://huggingface.co/datasets/cais/hle>
and <https://huggingface.co/datasets/QAQAQAQAQ/LiveCodeBench-Pro>.

Optional: download everything before long runs (datasets, Terminal-Bench
tasks, sandbox images):

```bash
docker compose run --rm bench prefetch --images
```

## 1. Pulling benchmarks, now and later

- Datasets download on first use and stay cached (`hf-cache` volume; Harbor
  tasks under `.home/`).
- `docker compose run --rm bench list` shows every task in the installed
  inspect_evals (250 today). To add one, add an entry to
  `config/benchmarks.yaml` that names it. That's all.
- New benchmarks reach you when inspect_evals / Harbor ship them. Rebuild to
  get them:

  ```bash
  docker compose build --pull --no-cache
  ```

  For a comparison campaign, pin versions so every model runs the same
  benchmark code: `INSPECT_EVALS_VERSION="==0.30.0" HARBOR_VERSION="==0.28.0" docker compose build`.
- Any dataset in Harbor's registry (it hosts many benchmark adapters) can be
  added the way `terminal_bench` is: `runner: harbor` + `dataset: name@version`.
- For anything else, write an Inspect task in `custom_tasks/` and reference
  it as `custom_tasks/file.py@function` (`arc_agi.py` is a ~100-line example).

## 2. Plugging in a model to test

Add an entry to `config/models.yaml`:

```yaml
my-model:
  model: openai-api/<label>/<model id>     # any OpenAI-compatible server
  base_url: http://host:8000/v1
  api_key_env: MY_KEY                      # variable name in .env
  config: {max_tokens: 32768, temperature: 1.0}
  max_connections: 8
```

Native providers work too (`anthropic/...`, `openai/...`, `google/...`,
`together/...`, `vllm/...`: see Inspect's provider list). Use a different
`<label>` for each endpoint so the logs can tell them apart. The same entry
drives Terminal-Bench: the runner turns it into Harbor's `--model`,
`--base-url` and `--api-key-name`.

## 3. Plugging in a judge (and the τ²-bench user)

Judges and user simulators are ordinary entries in `models.yaml`. Pick them
per run with `--judge` and `--user-sim`, or set `default_judge` /
`default_user_sim` in `benchmarks.yaml`. Each benchmark's `roles:` says which
of the two it needs. Benchmarks without `roles:` never call a helper model.

Keep helpers identical across the models you compare. Don't pick a judge from
the same family as the models under test (judges tend to favour their own family).

## Running

Smoke test first. `mock` is an offline fake model that exercises datasets,
sandboxes and scoring without spending tokens (Terminal-Bench uses Harbor's
do-nothing agent):

```bash
docker compose run --rm bench run -m mock -j mock --user-sim mock -b all --limit 1
```

Then a small real comparison:

```bash
docker compose run --rm bench run \
  -m deepseek-4.1-flash-api,deepseek-4.1-pro-api,deepseek-4.1-flash-spark \
  -b all --limit 20 --run-name pilot
```

Full run: drop `--limit`. If a run dies, run the same command again with the
same `--run-name`: finished samples are kept and only the rest run again.

Results:

```bash
docker compose run --rm bench report       # table, results/summary.csv, results/scores*.png
```

```bash
docker compose --profile viewer up viewer  # http://localhost:7575, every Inspect transcript
```

Override a task argument for one run: `-T hle.only_hle_verified_gold=true`.

## The DeepSeek / DGX Spark comparison

- **Run this harness on an x86_64 machine, not on the Sparks.** Several
  sandbox images (GDPval, many Terminal-Bench tasks) are `linux/amd64` only.
  The Sparks only serve the model over HTTP.
- **Serving 4.1 Flash on two Sparks.** Any OpenAI-compatible server works
  (vLLM or SGLang across both boxes over the ConnectX-7 link, e.g. Ray +
  `--tensor-parallel-size 2`; NVIDIA's DGX Spark playbooks cover the two-node
  setup). Two things the benchmarks need from it:
  1. **Tool calling enabled.** τ²-bench and GDPval are tool-using agents: in
     vLLM, `--enable-auto-tool-choice --tool-call-parser <DeepSeek parser for this model>`.
     Without it they score ~0 for reasons unrelated to model quality.
     (Terminus-2 drives the terminal through plain text and doesn't need it.)
  2. A **reasoning parser** if the model thinks, so the reasoning isn't mixed
     into the answer, and a context length at least as large as `max_tokens`
     plus the prompt (agent transcripts get long).
- **Keep generation settings identical** across the three entries
  (`max_tokens`, temperature, thinking on/off). Otherwise the comparison
  measures settings, not models or quantisation.
- **Budget time for the Spark.** Its memory bandwidth limits decoding speed,
  so the agentic suites (Terminal-Bench, GDPval, τ²-bench) and HLE's 2,500
  long-reasoning answers take a long time. Pilot with `--limit` and extrapolate.
- **Scores are noisy.** ARC-AGI-2 (120), FrontierScience (160) and the τ²
  domains (50–114) are small: differences of a few points are within the
  stderr shown by `report`. Use `--epochs 3` on small sets if you need to tell
  close models apart.

## About the judge-graded scores

- **GDPval:** OpenAI's official metric is the win rate against human experts,
  judged pairwise on OpenAI's servers. Here the score is the fraction of rubric
  points earned (the rubrics ship with the dataset), graded by your judge.
  Use it to compare your models with each other, not with OpenAI's
  leaderboard. (Optional: OpenAI's official grading is an external service;
  the deliverables it needs are saved in `gdpval_hf_upload/`.)
- **HLE / FrontierScience / IMO-AnswerBench / ArXivMath:** the judge only decides whether an answer matches
  the reference (or which rubric points it earns), so the scores are
  comparable with published ones that use a similarly strong judge.

## Notes

- The runner gets `/var/run/docker.sock` so it can start sandboxes, which
  gives it root-equivalent access to the host. Model-written code runs inside
  those sandboxes. Use a dedicated machine or user for this.
- The container runs as root; at the end of each command it hands `logs/`,
  `results/`, `gdpval_hf_upload/` and `.home/` back to the folder's owner.
