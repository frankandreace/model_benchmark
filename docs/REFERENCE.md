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
| `lab_bench` | LAB-Bench, 8 subtasks (public ~80%; FutureHouse holds back the rest) | multiple choice: accuracy, plus precision and coverage | – |
| `bixbench` | BixBench v1.5 (205 questions, 59 real datasets) | agent analyses data in R/Python; upstream graders: string match, numeric range, judge | judge |
| `labbench2` | LABBench2 (~1,900 open-answer tasks, 15 subsets; gated) | `seqqa2` and `cloning`: official validators and cloning simulator; other subsets: judge with the official prompts | judge |
| `proteingym` | ProteinGym v1.3 (217 deep mutational scans) | rank 50 variants per assay; Spearman ρ with the measured effects | – |
| `bindinggym` | BindingGYM (25 protein-protein binding scans) | rank 50 variants per assay; Spearman ρ with the measured effects | – |

Everything here runs on your own machine. Benchmarks that only their owners
can run were left out and replaced:

- **OpenAI's biology benchmarks** (GeneBench-Pro: 10 of 129 questions public;
  BioBasicsBench: not released) → `lab_bench` and `bixbench` from FutureHouse.
  BixBench3 (2026) is gated by Edison Scientific; `bixbench` uses the public v1.5.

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
results/                 written by `report`: summary.csv, per_question.csv, scores*.png, usage*.png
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

Three datasets are gated on Hugging Face. With the account that owns
`HF_TOKEN`, request access to all of them: <https://huggingface.co/datasets/cais/hle>,
<https://huggingface.co/datasets/QAQAQAQAQ/LiveCodeBench-Pro> and
<https://huggingface.co/datasets/EdisonScientific/labbench2>.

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

**Only program-graded benchmarks:** `--deterministic` (with no `-b`, it means
all of them) runs only benchmarks whose score comes from a program (tests,
exact match, validators, correlation). No judge or simulated-user model is
called. For LABBench2 this runs only the `seqqa2` and `cloning` subsets, logged as
`labbench2-deterministic`. Benchmarks choose how they're treated with
`deterministic:` in `benchmarks.yaml`.

```bash
docker compose run --rm bench run -m my-model --deterministic
```

**Random samples:** `--sample N --seed S` runs N randomly drawn samples of
each benchmark task. For multi-task benchmarks such as `lab_bench` and `tau2`,
that's N per subtask; for Terminal-Bench, N tasks. The same seed draws the same
samples (default 0), so models compared with the same seed see the same
questions, and a resumed run finds them again. `--bench` is another name for `-b`.

```bash
docker compose run --rm bench run -m my-model --bench proteingym --sample 20 --seed 7
```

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

## Tokens and timing

`bench report` records, for every benchmark x model, per question and in
total:

| Column | Meaning |
|---|---|
| `tokens_in/out/reasoning/cache_read`, `tokens_total` | the tested model's own calls only |
| `helper_tokens` | judge and simulated-user calls, kept separate |
| `model_s` | time inside the tested model's successful API calls: no tools, no judge, no failed attempts, no retry backoff, no waiting for a connection. **Use this to compare speed.** |
| `working_s` | everything active: model + tools/sandbox + judge, minus waits |
| `wall_s` | everything, waits included |
| `run_wall_s` | first question start to last question end for that model's run |
| `agent_s` | Terminal-Bench only: Harbor doesn't time single model calls, so this is the agent phase (model + terminal commands) |
| `retries`, `model_calls`, `errors` | per question, summed |

Per-question numbers add up a question's attempts (ARC-AGI-2's two tries
count as one question). The tables print medians; `summary.csv` also has mean
and p90, and `per_question.csv` has every question.

Things that still affect timing, by design:
- `model_s` includes queueing **inside** the provider or your vLLM server.
  A server answering 8 requests at once answers each more slowly than with
  1. To compare the Spark with the API on speed, run both with the same
  `max_connections` in `models.yaml`.
- `run_wall_s` depends on `max_connections` and `max_samples`, and spans any
  gap if a run was stopped and resumed.
- Models in one `bench run` run at the same time; on a shared machine they
  compete for CPU during tool and sandbox work (`working_s`), not `model_s`.

`verification/timing/run.sh` checks all of this end to end against a fake
model server with a known delay and token counts: model time must equal
calls x delay (judge and queueing excluded), tokens must match exactly.

## BixBench notes

- The sandbox is FutureHouse's analysis environment (R 4.3 + Bioconductor,
  Python bio stack), vendored in `custom_tasks/bixbench_env/` and built
  locally because FutureHouse publishes it only for arm64. First build takes
  about 30 minutes and gives a 13 GB image; `prefetch --images` or the first
  run does it. Three local changes, explained at the top of its Dockerfile:
  the Python packages in `requirements.txt` are installed with pip at the same
  versions, because the conda solver never finished on x86_64; zarr is held
  below 3 so scanpy imports; and Keras uses the PyTorch backend.
- Each question's data capsule is downloaded once (59 capsules, ~6 GB) and
  only its `CapsuleData-*` folder goes into the sandbox. The zips also contain
  the executed solution notebooks, which are never extracted.
- No internet in the sandbox by default. A few questions use tools that call
  web services (Enrichr, MyGene); `-T bixbench.allow_internet=true` allows it,
  at the risk of the agent looking up the source papers.
- Scores aren't directly comparable with FutureHouse's published numbers:
  their agent works in a Jupyter notebook, this one uses bash/python tools.

## LABBench2 notes

- Gated on Hugging Face (see Setup). Attached files (sequences, tables,
  figures, PDFs) come from Edison Scientific's public storage bucket and are
  cached under the `hf-cache` volume.
- Grading uses the official harness (`github.com/EdisonScientific/labbench2`,
  pinned in the Dockerfile): `seqqa2` and `cloning` answers are checked by its
  validators and cloning simulator; `dbqa2`, `figqa2*`, `tableqa2*`,
  `suppqa2*` and the rest by your judge with the official prompts.
- `mode: inject` (default) pastes text attachments into the prompt and skips
  questions that need images or PDFs, which a text-only model can't see. Set
  `-T labbench2.mode=file` for multimodal models: images and PDFs are then
  attached. Scores from the two modes aren't comparable.
- The model answers in one turn without tools, like the official default
  runner.

## ProteinGym and BindingGYM notes

- Each sample is one assay: wild-type sequence(s), a short description of
  the assay, and 50 variants. Every model sees the same 50 variants, drawn
  with `variant_seed`. The model ranks them, and the score is Spearman's ρ
  between its ranking and the measured effects (1 = perfect, 0 = random, can be negative).
  The benchmark score is the mean ρ over assays. Per-assay ρ is in the logs.
  ProteinGym's leaderboard averages by protein, then by function category.
- This follows PG-LLM's setup (sequence + assay description + 50 variants,
  no alignments or structures). PG-LLM's exact prompt and variant draw aren't
  public, so compare your models with each other, not with the paper.
- Variants the model leaves out of its ranking share the last rank. If it
  gives no `RANKING:` line at all, the assay scores 0.
- Data: ProteinGym v1.3 substitutions (43 MB zip) and the BindingGYM Zenodo
  archive (166 MB), downloaded once into the `hf-cache` volume.
- The score chart puts these on their own -1..1 panel below the percentage
  panel.

## About the judge-graded scores

- **GDPval:** OpenAI's official metric is the win rate against human experts,
  judged pairwise on OpenAI's servers. Here the score is the fraction of rubric
  points earned (the rubrics ship with the dataset), graded by your judge.
  Use it to compare your models with each other, not with OpenAI's
  leaderboard. (Optional: OpenAI's official grading is an external service;
  the deliverables it needs are saved in `gdpval_hf_upload/`.)
- **HLE / FrontierScience / IMO-AnswerBench / ArXivMath / LABBench2 / BixBench:** the judge only decides whether an answer matches
  the reference (or which rubric points it earns), so the scores are
  comparable with published ones that use a similarly strong judge.

## Notes

- The runner gets `/var/run/docker.sock` so it can start sandboxes, which
  gives it root-equivalent access to the host. Model-written code runs inside
  those sandboxes. Use a dedicated machine or user for this.
- The container runs as root; at the end of each command it hands `logs/`,
  `results/`, `gdpval_hf_upload/` and `.home/` back to the folder's owner.
