# model_benchmark

Run AI benchmarks against any model API, on your own machine, with Docker.
All details are in [docs/REFERENCE.md](docs/REFERENCE.md).

**Benchmarks:** HLE · FrontierScience · IMO-AnswerBench · ArXivMath ·
ARC-AGI-2 · LiveCodeBench Pro · τ²-bench · Terminal-Bench 2.0 · GDPval ·
LAB-Bench · LABBench2 · BixBench · ProteinGym · BindingGYM

## 1. Download

You need Linux on x86_64, Docker with the Compose plugin, and about 50 GB of
free disk for sandbox images and datasets (about 70 GB with BixBench: its
analysis environment image is 13 GB and its data ~6 GB).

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
  to [cais/hle](https://huggingface.co/datasets/cais/hle),
  [LiveCodeBench-Pro](https://huggingface.co/datasets/QAQAQAQAQ/LiveCodeBench-Pro) and
  [LABBench2](https://huggingface.co/datasets/EdisonScientific/labbench2).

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

**Only benchmarks graded by a program** (no judge model involved):

```bash
docker compose run --rm bench run -m my-model --deterministic
```

**A random sample** of one benchmark, reproducible with the seed:

```bash
docker compose run --rm bench run -m my-model --bench proteingym --sample 20 --seed 7
```

- `-m`: models to test (names from `models.yaml`)
- `-j`: the judge, for benchmarks graded by a model
- `--user-sim`: the simulated customer in τ²-bench
- `--sample N --seed S`: N random samples per benchmark task; same seed, same samples

## 4. See results

Score table, token and time tables, and charts in `results/`:
`scores.png` (one bar per model per benchmark, with 95% confidence
intervals), `usage.png` (tokens and model time per question), plus
`summary.csv` (every run) and `per_question.csv` (every question):

```bash
docker compose run --rm bench report
```

Browse every question and answer at <http://localhost:7575>:

```bash
docker compose --profile viewer up viewer
```

## Cost and time: DeepSeek estimate

Estimated before any real run, for **one tested model** doing the full run.
Expect anything from half to twice these numbers; after the pilot, `bench report`
gives measured tokens and time per question to scale up instead.

| Benchmark | Questions | Tokens in / out (M) | V4.1 Flash $ | V4 Pro $ | Judge + user $ | API hours | 2× Spark hours |
|---|---|---|---|---|---|---|---|
| HLE (text-only) | ~2,150 | 1.3 / 25.8 | 31 | 104 | 77 | 6 | 120 |
| FrontierScience | 160 | 0.1 / 2.4 | 3 | 10 | 9 | 0.5 | 11 |
| IMO-AnswerBench | 400 | 0.2 / 6.0 | 7 | 24 | 12 | 1.3 | 28 |
| ArXivMath | 57 | 0.03 / 1.1 | 1 | 5 | 2 | 0.2 | 5 |
| LAB-Bench | 1,967 | 3.0 / 5.9 | 8 | 27 | 0 | 1.3 | 28 |
| BixBench | 205 | 103 / 8.2 | 16 | 63 | 7 | 14 | 41 |
| ARC-AGI-2 (2 attempts) | 167 × 2 | 2.0 / 7.3 | 9 | 32 | 0 | 1.6 | 34 |
| LiveCodeBench Pro | ~584 | 0.9 / 11.7 | 14 | 47 | 0 | 2.5 | 54 |
| τ²-bench | 278 | 111 / 7.0 | 14 | 54 | 113 | 3 | 34 |
| Terminal-Bench 2.0 | 89 | 134 / 5.3 | 13 | 53 | 0 | 9 | 28 |
| GDPval | 220 | 198 / 13.2 | 29 | 112 | 40 | 12 | 67 |
| **Total** | | **553 / 94** | **~150** | **~530** | **~260** | **~51** | **~450 (≈19 days)** |

- **Not in the table:** LABBench2, ProteinGym and BindingGYM. Run a pilot
  (`--sample 20`) and scale up the measured numbers from `bench report`.
- **Prices** (December 2026, per million tokens, DeepSeek peak rates; off-peak
  is half, and peak is only weekdays 01:00–04:00 and 06:00–10:00 UTC):
  `deepseek-flash` (V4.1-Flash-1017) $0.30 input / $0.006 cached / $1.20 output;
  `deepseek-v4-pro` $1.32 / $0.044 / $3.96. Judge Claude Opus 5.5 $4 / $20;
  τ²-bench user GPT-5.5 $5 / $0.50 cached / $30.
- **Judge + user** is paid again for every model you test, whatever serves it
  (the Spark too).
- **Tokens:** a thinking model with `max_tokens: 32768`. Agent benchmarks
  (BixBench, τ², Terminal-Bench, GDPval) re-send the conversation every turn,
  so they are mostly input, assumed 80–85% cached. HLE and LiveCodeBench Pro
  question counts are published figures; the rest are counted from the datasets.
- **API hours:** benchmarks run one after another, up to 32 requests at once at
  ~40 tokens/s each. Sandbox and tool time come on top.
- **Spark hours:** DeepSeek V4.1 Flash on two DGX Sparks (vLLM, tensor parallel 2,
  routed experts quantized to ~2.8 bits so it fits; see
  [docs/DGX_SPARK_VLLM.md](docs/DGX_SPARK_VLLM.md)): ~60 tokens/s in total with
  2 requests at once, ~2,000 tokens/s prompt reading. Three or four Sparks are
  faster and can run the unquantized model.

## Adding things later

- **New benchmark:** add an entry to [config/benchmarks.yaml](config/benchmarks.yaml).
  `docker compose run --rm bench list` shows the 250+ ready-made ones.
- **Newer benchmark versions:** `docker compose build --pull --no-cache`.
