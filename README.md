# model_benchmark

Run AI benchmarks against any model API, on your own machine, with Docker.
All details are in [docs/REFERENCE.md](docs/REFERENCE.md).

**Benchmarks:** HLE · FrontierScience · IMO-AnswerBench · ArXivMath ·
ARC-AGI-2 · LiveCodeBench Pro · τ²-bench · Terminal-Bench 2.0 · GDPval

## 1. Download

You need Linux on x86_64, Docker with the Compose plugin, and about 50 GB of
free disk for sandbox images and datasets.

Copy this folder to the machine (or `git clone` it if it's in a repo), then:

```bash
cd model_benchmark
```

## 2. Set up

**Keys.** Create your `.env` and fill in the keys you need:

```bash
cp .env.example .env
```

- One API key per model provider you'll test or use as a judge.
- `HF_TOKEN`: a Hugging Face read token. With that account, request access
  to [cais/hle](https://huggingface.co/datasets/cais/hle) and
  [LiveCodeBench-Pro](https://huggingface.co/datasets/QAQAQAQAQ/LiveCodeBench-Pro).

**Models.** Edit [config/models.yaml](config/models.yaml). One entry per
endpoint: the models you test and the models that judge. Any
OpenAI-compatible server works:

```yaml
my-model:
  model: openai-api/mylabel/model-id     # model-id = what the server expects
  base_url: http://my-server:8000/v1
  api_key_env: MY_KEY                    # variable name in .env
  config: {max_tokens: 32768, temperature: 1.0}
```

**Build** the image (5–10 min):

```bash
docker compose build
```

**Download the benchmarks** (optional, otherwise they download on first run):

```bash
docker compose run --rm bench prefetch --images
```

## 3. Run

Always run from this folder.

**Check the setup** with the built-in fake model (free, a few minutes):

```bash
docker compose run --rm bench run -m mock -j mock --user-sim mock -b all --limit 1
```

**Pilot:** 20 questions per benchmark:

```bash
docker compose run --rm bench run -m my-model,other-model -j claude-opus-5.5 -b all --limit 20 --run-name pilot
```

**Full run:** drop `--limit`. Pick benchmarks with `-b`, e.g. `-b hle,arc_agi_2`.
If a run stops, repeat the same command with the same `--run-name` to resume.

- `-m`: models to test (names from `models.yaml`)
- `-j`: the judge, for benchmarks graded by a model
- `--user-sim`: the simulated customer in τ²-bench

## 4. See results

Score table, plus charts `results/scores.png` and `results/scores-dark.png`
(one bar per model per benchmark, with 95% confidence intervals; every run
is in `results/summary.csv`):

```bash
docker compose run --rm bench report
```

Browse every question and answer at <http://localhost:7575>:

```bash
docker compose --profile viewer up viewer
```

## Adding things later

- **New benchmark:** add an entry to [config/benchmarks.yaml](config/benchmarks.yaml).
  `docker compose run --rm bench list` shows the 250+ ready-made ones.
- **Newer benchmark versions:** `docker compose build --pull --no-cache`.
