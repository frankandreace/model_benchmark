# Serving DeepSeek V4.1 Flash on two DGX Sparks with vLLM

A step-by-step guide that explains the technical points as it goes.
At the end, the two Sparks serve DeepSeek V4.1 Flash as one OpenAI-compatible
API, and this harness benchmarks it as `deepseek-4.1-flash-spark`.

Written December 2026 from NVIDIA's DGX Spark playbooks, the vLLM recipe for
DeepSeek V4.1 Flash, and the community two-Spark setups listed under
[Sources](#sources). Nothing here has been run on your machines yet. The
software moves fast: where a step says to use the version a repository pins,
use that version, not the one an older note mentions.

---

## 0. The short version, and one thing to know first

**The official model does not fit on two Sparks.** The official checkpoint,
`deepseek-ai/DeepSeek-V4.1-Flash-1017`, is 476 GiB:

- 183 GiB of Engram lookup tables, which can stay on disk (§1.4);
- about 292 GiB of weights that must sit in memory.

Two Sparks give about 2 × 121.7 GiB ≈ 243 GiB of usable memory. That is less
than 292 GiB before counting the KV cache (§1.6). One three-Spark setup lists
145 GiB per Spark for two Sparks, against 121.7 GiB available.

So two Sparks can only run V4.1 Flash with its routed experts compressed
further. The setup in this guide uses
[0xSero/DeepSeek-V4.1-Flash-Spark](https://huggingface.co/0xSero/DeepSeek-V4.1-Flash-Spark):

- **Routed experts** (most of the weights): EXL3 quantization, about 2.8 bits
  per weight on average.
- **Everything else:** unchanged from DeepSeek's checkpoint (attention, shared
  experts, routers, Engram tables, drafter, vision).

**What this means for the benchmark.** The Spark entry measures a quantized
V4.1 Flash, not the model DeepSeek's API serves.

- **Measured difference:** the checkpoint's authors compared it with the
  original model. They report a mean KL divergence of 0.07 nats and the same
  top-1 token about 92% of the time. In plain terms, about 1 token in 12 would
  have a different first choice.
- **How to read the scores:** a score gap between `deepseek-4.1-flash-api` and
  `deepseek-4.1-flash-spark` is mostly the cost of quantization plus serving
  differences. It is a fair measure of "what I get running it at home". It is
  not a measure of the model.

**Alternatives:**

| Option | Model | Notes |
|---|---|---|
| **2 Sparks, vLLM, EXL3 experts (this guide)** | V4.1 Flash, ~2.8-bit experts | ~40 tok/s single request; only 2 requests at once |
| 3 Sparks | V4.1 Flash, native weights | Tested community setup uses SGLang, not vLLM ([MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-DGX-Sparks)) |
| 4 Sparks | V4.1 Flash, native weights (vLLM) or 3.5–4 bit (TensorFold) | Needs a switch or a patched ring |
| 2 Sparks, older V4 Flash (0731), FP8 | A different, older model | Fits natively, but the API no longer serves it, so no API comparison |
| 2 Sparks, ds4 | V4.1 Flash, ~2-bit experts | One request at a time on Spark |

---

## 1. Concepts you need

### 1.1 The machine: what a DGX Spark is

- **One GB10 chip.** An Arm CPU and a Blackwell GPU in one package.
- **128 GB of unified memory.** The CPU and the GPU share the same memory;
  about 121.7 GiB is usable for the model and its working memory. A normal PC
  with a graphics card has separate RAM and VRAM. Two consequences:
  - Anything the operating system, Docker or a page cache uses comes out of
    the model's budget.
  - If the model takes all of it, the whole machine freezes, not just the
    GPU program (§4.3).
- **Memory bandwidth is the speed limit.** It is about 273 GB/s. Generating
  one token means reading every weight that token uses from memory once. So
  output speed is roughly:

  ```
  tokens/s ≈ memory bandwidth / bytes read per token
  ```

  This is why mixture-of-experts models (§1.2) suit the Spark: each token
  reads only a small part of the model.
- **A ConnectX-7 network card with two QSFP ports.** Each port runs at
  200 Gb/s. This is what links the two Sparks (§1.7).

### 1.2 The model: DeepSeek V4.1 Flash

**Mixture of experts (MoE).** Each of the 40 layers has 384 small feed-forward
networks called routed experts, plus one shared expert. A small router picks
the 6 best-suited routed experts for each token, and only those run.

**Size:**
- 552B parameters in the backbone. About 16B are used per generated token, and
  8B per prompt token in prefill.
- Plus 196B parameters of Engram tables (§1.4).
- Plus a ~14B drafter for speculative decoding (§1.5).
- About 763B in total.

**Back-of-envelope speed on two Sparks.** Each Spark holds half of the
weights, so each one reads its half of the ~16B active parameters per token.
At ~3 bits per weight that is about 3 GB per Spark, which takes about 11 ms
at 273 GB/s. The ceiling is therefore about 90 tok/s. Measured speed is
30–40 tok/s, because of attention, the KV cache, network waits (§1.7) and
kernel overhead. This rough sum says why the Spark is slow, and why adding
more requests at once raises total throughput: the weights are read once and
used for several requests.

**Thinking.**
- V4.1 Flash reasons before answering, and thinking is on by default.
- How hard it thinks is set per request with `reasoning_effort` (1–100;
  `low`=25, `high`=50, `xhigh`=75, `max`=100 in vLLM).
- With `"chat_template_kwargs": {"thinking": false}` it answers directly.
- DeepSeek's own evaluations use effort 100. Their sampling settings are
  temperature 1.0, top_p 1.0, and a very large token budget.

### 1.3 Quantization: what "2.8 bits" means

Weights are numbers. Storing each one in fewer bits makes the model smaller
and faster, at some cost in accuracy.

| Format | Bits per weight | Where it's used |
|---|---|---|
| BF16 | 16 | Embeddings, output head |
| FP8 (MXFP8) | ~8 | DeepSeek's attention and dense layers |
| MXFP4 | ~4.25 | DeepSeek's routed experts in the official checkpoint |
| EXL3 (this guide) | 2 / 3 / 5 mixed, ~2.77 on average | Routed experts only |

- **"MX" formats** store a small block of numbers with one shared scale factor.
  The "UE8M0 block scales" in the recipe are those factors.
- **EXL3** (from exllamav3) uses a codebook ("trellis") to pack weights below
  4 bits with less damage than simple rounding. The checkpoint gives each
  expert 2, 3 or 5 bits depending on how sensitive it is.
- **How the loss is measured:** run the original and the quantized model on
  the same text and compare their next-token probabilities.
  - KL divergence is 0 if they are identical.
  - Top-1 agreement is how often both pick the same most likely token.

  The 0.07 nats and 92% in §0 come from this test.

### 1.4 Engram tables: why 183 GiB can stay on disk

- V4.1 adds two large lookup tables, in layers 1 and 14. Each has about
  384 million rows of 256 numbers.
- For each token, the model hashes the last 2, 3 and 4 tokens (the n-grams)
  and fetches a handful of rows. Those rows are mixed into the layer's output
  through a learned gate.
- Because only a few rows are read per token, the tables don't need to be in
  fast memory. vLLM can keep them on the NVMe disk and read rows on demand
  (`"table_memory":"disk"`). It can also keep them in pinned CPU memory
  (`"cpu_offload":true`). That is useless on a Spark, where CPU memory and GPU
  memory are the same pool.
- **Cost:** each Spark needs its own copy of the tables on its local disk,
  2 × ~98 GB per node.

### 1.5 Speculative decoding (DSpark)

- A small drafter model guesses the next several tokens (up to 7 here).
- The big model then checks all of them in a single pass, which costs about
  the same as generating one token, because the weights are read once.
- Every guess that matches is a token gained for free. At the first wrong
  guess, the big model's own token is used instead.
- **It doesn't change the answers.** With standard rejection sampling, the
  output follows the same probabilities as the big model alone. It only
  changes the speed.
- V4.1 replaced V4's MTP drafter with DSpark.

### 1.6 KV cache, context length and concurrency

- **KV cache:** while reading a prompt, the model stores per-token attention
  data so it never has to reprocess earlier tokens. Its size grows with
  context length × the number of requests running at once.
- **Why V4.1's is small:** compressed and sparse attention, stored in FP8
  (`--kv-cache-dtype fp8`).
- **This setup's budget:**
  - The model uses almost all of each Spark's memory, leaving about 2.7 GB for
    the KV cache (`--kv-cache-memory-bytes 2700000000`).
  - That holds about 2 million tokens in total.
  - Requests are capped at 262,144 tokens of context (`--max-model-len`).
  - At most 2 requests run at once (`--max-num-seqs 2`). Extra requests queue.
- **Prefix caching:** an agent re-sends the whole conversation every turn.
  vLLM recognizes the part it has already processed and skips it
  (`--enable-prefix-caching`). This is what keeps the agent benchmarks
  (τ²-bench, Terminal-Bench, GDPval, BixBench) workable.

### 1.7 Tensor parallelism over the network

| Kind of parallelism | How the model is split | On two Sparks |
|---|---|---|
| **Tensor parallel (TP)**, this guide | Each weight matrix is cut in half; both Sparks work on every token | Uses both Sparks' bandwidth for every token |
| Pipeline parallel | Spark A has layers 1–20, Spark B layers 21–40 | One Spark idles while the other works on a request |
| Expert parallel | Each Spark holds different experts | Used on large clusters |

**How TP works on one token:**

1. Each Spark multiplies the token by its half of a layer's weights.
2. The two halves of the result must be added together: an **all-reduce**.
   Each Spark sends its partial result to the other.
3. Both Sparks continue with the full result.

That happens about twice per layer, so about 80 times per token over 40
layers.

**Why latency matters more than bandwidth.** Each message is small: 5,120
numbers × 2 bytes ≈ 10 KB per token. With ~80 round trips per token, the
waiting time adds up:

- at ~20 µs each (RDMA), ~2 ms per token;
- at ~100 µs each (TCP through the kernel), ~8 ms per token, which is a large
  share of a ~25 ms token.

These numbers are illustrative.

**The network pieces:**

- **RDMA / RoCE v2.** RDMA lets one card write straight into the other
  machine's memory, without going through the operating system. RoCE v2 is
  RDMA carried over Ethernet/IP. That's what the ConnectX-7 cards do.
- **NCCL.** NVIDIA's library that performs the all-reduce. It must be told
  which RDMA device and which network interface to use (§5).
- **Gloo, and vLLM's own control messages.** Startup coordination ("I'm rank
  1, I'm ready") goes over ordinary TCP on the same link.
- **Ranks.** Each process in the group has a number. The head (rank 0) also
  runs the HTTP API. The worker (rank 1) runs `--headless`, with no API.
- **One cable shows up as two interfaces.** On the Spark, the ConnectX-7 is
  attached through two PCIe links, so one physical port appears to Linux as
  two network interfaces, the two "rails". Their names:
  - netdev `enp1s0f0np0`, RDMA device `rocep1s0f0`;
  - netdev `enP2p1s0f0np0`, RDMA device `roceP2p1s0f0`.

  Using both gives the full speed. The launch script in §8 detects them.

**Why identical machines matter.** In TP, every token waits for the slower
Spark at every layer. One setup measured 2.4× faster prefill after giving both
Sparks the same driver, kernel and firmware.

### 1.8 What the benchmark harness needs from the server

- **A tool-call parser** (`--tool-call-parser deepseek_v41 --enable-auto-tool-choice`).
  - The model writes tool calls in DeepSeek's own text format.
  - The parser turns them into OpenAI `tool_calls`.
  - Without it, τ²-bench, GDPval and BixBench score near zero.
- **A reasoning parser** (`--reasoning-parser deepseek_v41`). It moves the
  thinking into a separate `reasoning` field, so judges and graders see only
  the final answer.
- **DeepSeek's tokenizer mode** (`--tokenizer-mode deepseek_v41`). The
  checkpoint ships no chat template; vLLM builds the prompt with DeepSeek's own
  encoding code.

---

## 2. What you need

| Item | Detail |
|---|---|
| Two DGX Sparks | Same memory size (128 GB), DGX OS |
| One QSFP cable | QSFP112 direct-attach copper (DAC), from NVIDIA's approved list for Spark clustering |
| LAN | Both Sparks and the benchmark PC on the same network. You need each Spark's LAN IP |
| Disk on the head Spark | About 700 GB free on NVMe for download and reassembly |
| Disk on the worker Spark | About 470 GB free |
| Hugging Face account | For the download. Optionally a token, for speed |
| Time | Half a day for network and download; first start ~12 min |

**A note on trust.** This setup runs third-party software:
- a community container image, started with `--privileged`, which is full
  root on the Spark;
- a community checkpoint.

Use the Sparks for this job only, or read the repository's scripts before
running them.

---

## 3. Step 1: make the two Sparks identical

On **each** Spark:

1. Install all updates from the DGX Dashboard (OS, driver, firmware), and
   reboot.
2. Compare the versions:

   ```bash
   uname -r
   nvidia-smi --query-gpu=driver_version --format=csv,noheader
   cat /etc/dgx-release 2>/dev/null | head -5
   ```

   The output must be identical on both. If it isn't, update the older one.
3. Free the memory: stop any other model servers (Ollama, other containers,
   desktop apps that use the GPU):

   ```bash
   docker ps
   nvidia-smi
   free -g
   ```

   `free -g` should show about 115+ GB available before you start.

**Why:** §1.7, the slower Spark sets the pace. §1.1, anything else running
takes memory from the model.

---

## 4. Step 2: cable and network

### 4.1 Plug in the cable

One cable, **port 0 to port 0**. Port 0 is the QSFP port closest to the normal
Ethernet port. NVIDIA's playbook says a second cable doesn't add speed for two
Sparks.

### 4.2 Assign addresses and set up SSH (NVIDIA's helper script)

On the Spark that will be the **head**, as your normal user, not root:

```bash
git clone https://github.com/eugr/spark-vllm-docker.git
```

```bash
cd spark-vllm-docker
```

Preview what it will do, using each Spark's **LAN** IP:

```bash
./setup-cluster.sh <head-lan-ip> <worker-lan-ip> --topology direct --mtu 9000 --dry-run
```

Then run it for real, without `--dry-run`. It asks for your sudo password
once. What it does:

- **Addresses on the cable's interfaces,** from 10.20.0.0/16. The head gets
  `.11` and the worker `.12`, in the order you listed them. They are written to
  `/etc/netplan/98-spark-vllm-docker.yaml` on each Spark. These addresses
  exist only on the cable; your PC can't reach them.
- **MTU 9000 ("jumbo frames").** Each network packet can carry 9,000 bytes
  instead of 1,500, which means fewer packets and less overhead. Both ends must
  agree.
- **Passwordless SSH** both ways, with a dedicated key in
  `~/.ssh/spark-vllm-cluster/`. The launch script in §8 uses it to start the
  worker from the head.

Log out and back in (it adds you to the `docker` group), then let it check
itself:

```bash
./setup-cluster.sh --doctor --dry-run
```

**Expected:** `Doctor: all saved configuration, CX7 links, SSH, and Docker checks passed.`

**To undo everything:** `./setup-cluster.sh --restore`.

### 4.3 Check the link yourself

Run these on each Spark.

**1. Which RDMA device goes with which interface, and is it up?**

```bash
ibdev2netdev
```

The cabled port should show `(Up)`.

**2. The interfaces and their addresses:**

```bash
ip -br addr
```

The cable's interfaces should have their 10.20.x addresses.

**3. The RDMA port state:**

```bash
ibstatus
```

You want `state: ACTIVE` and `phys state: LinkUp`.

**4. The RoCE identities (GIDs):**

```bash
show_gids
```

A GID is the RDMA "address" of a port. Each port lists several. You want the
row with your 10.20 IPv4 address and `v2`, which is usually **index 3**. NCCL
must use that one (`NCCL_IB_GID_INDEX=3`). The wrong index makes the first
connection hang or fail with `local GID ::`.

**5. Jumbo frames really pass end to end.** From the head to the worker's
10.20 address (8,972 bytes = 9,000 minus 28 bytes of headers; `-M do` forbids
splitting the packet):

```bash
ping -c 3 -M do -s 8972 <worker-10.20-ip>
```

**6. RDMA bandwidth.** On the **worker**:

```bash
ib_write_bw -d rocep1s0f0 -x 3 --report_gbits
```

Then on the **head**:

```bash
ib_write_bw -d rocep1s0f0 -x 3 --report_gbits <worker-10.20-ip>
```

Use the RDMA device that `ibdev2netdev` showed as Up. Expect a figure in the
range of a 200 Gb/s link; this expectation is mine, not from NVIDIA's pages.
Tens of Gb/s means something is wrong: the wrong port or GID, or a cable or
mode problem.

Don't go further until all six checks pass. Network problems found later show
up as hangs that are hard to diagnose.

---

## 5. Step 3: protect the Sparks from running out of memory

§1.1: if the model fills the shared memory, the Spark freezes until its
watchdog reboots it. The setup in §8 leaves only 2–3 GiB free while serving,
so this can happen.

- **The guard.** The launch repository (§6) ships `memguard.sh`. It stops the
  model containers when available memory drops below 1 GiB. Run it on both
  Sparks whenever the model is up; the repository's README says how to start
  it.
- **If it fires:** lower `KV_BYTES` or `GPU_UTIL` (§8.2) before you raise the
  guard's floor.
- **Before each start, drop the file cache** to give the model a clean pool:

  ```bash
  sync && echo 3 | sudo tee /proc/sys/vm/drop_caches
  ```

---

## 6. Step 4: download the model

This uses the [0xSero/DeepSeek-V4.1-Flash-Two-Sparks](https://github.com/0xSero/DeepSeek-V4.1-Flash-Two-Sparks)
repository, the documented vLLM recipe for V4.1 on two Sparks. Clone it on
the **head**:

```bash
git clone https://github.com/0xSero/DeepSeek-V4.1-Flash-Two-Sparks.git ~/dsv41
```

```bash
cd ~/dsv41
```

Read its README before you go on. It pins the exact checkpoint revision and
container image; use those, not the ones quoted in any older note.

Download on the head (several hundred GB; hours on a slow line):

```bash
scripts/download.sh
```

What the script does:

1. Downloads the checkpoint to `~/models/DeepSeek-V4.1-Flash-Spark`. That is
   about 462 GB: 221.5 GB of unchanged DeepSeek tensors plus 240.4 GB of EXL3
   expert banks.
2. Reassembles the Engram tables. They are uploaded in parts; this step joins
   them back into two ~98 GB files. During this step the head needs about
   197 GB of extra space.
3. Checks the SHA-256 of the result and deletes the parts.

If a download stalls, `HF_HUB_DISABLE_XET=1` switches the Hugging Face client
to plain HTTP downloads.

Copy to the worker over the cable, which is much faster than downloading
twice. Check the script's usage line for its arguments (the worker's address
and the path):

```bash
scripts/copy-to-peer.sh
```

Each Spark must have its own full copy at the same path. §1.4: every rank
reads the Engram tables from its own local disk.

---

## 7. Step 5: the container image

The launch script runs vLLM inside a container image built for the Spark:

- a vLLM build with GB10 kernels (the "B12X" backends);
- the EXL3 expert support.

Stock `vllm/vllm-openai` doesn't have these. The vLLM recipe for V4.1 doesn't
list the Spark, and upstream vLLM produced NaN outputs on V4.1 at one point.

Pull the image the repository pins on **both** Sparks before the first start,
so the first start isn't a 30 GB download:

```bash
docker pull <image@sha256:... from the repository's launch.sh>
```

---

## 8. Step 6: start the server

### 8.1 Start it

The launcher reads the API key from the file `api_key` in the repository
folder. If the README doesn't say it creates one, make one yourself:

```bash
openssl rand -hex 24 > ~/dsv41/api_key
```

Then, on the head, with the worker's cable address:

```bash
WORKER=<user>@<worker-10.20-ip> scripts/launch.sh
```

| Command | What it does |
|---|---|
| `scripts/launch.sh status` | Shows whether both ranks are running |
| `scripts/launch.sh logs r0` / `logs r1` | Follows the head's / worker's log |
| `scripts/launch.sh stop` | Stops both |

**What happens:**

1. **The worker starts first, over SSH.** It runs `--node-rank 1 --headless`,
   loads its half of the weights, and waits for the head.
2. **The head starts,** with `--node-rank 0`.
   - The two connect: TCP first (Gloo), then NCCL over RDMA.
   - Each loads its half of the model.
   - The GPU kernels compile; this is cached after the first time.
   - The API opens on port 8000.
3. **First start takes about 12 minutes,** and the script waits up to 45.
   Later starts are faster.

### 8.2 What every setting means

The launcher sets these; you don't type them. They're listed so you can read
the logs and change things knowingly.

**Container flags** (`docker run`):

| Flag | Why |
|---|---|
| `--gpus all` | Gives the container the GPU |
| `--network host` | Uses the Spark's own network interfaces; required for RDMA and so the ranks find each other |
| `--ipc host`, `--shm-size 32g` | Large shared memory between processes in the container |
| `--privileged` | Access to the RDMA devices (`/dev/infiniband`). This is root-equivalent |
| `--ulimit memlock=-1` | RDMA must lock ("pin") memory so the network card can write into it directly |
| `-v $MODEL_DIR:/model:ro` | The checkpoint, read-only |

**Network settings** (environment variables):

| Variable | Value | Meaning |
|---|---|---|
| `NCCL_IB_DISABLE` | `0` | Use RDMA, not TCP, for the all-reduce |
| `NCCL_IB_HCA` | e.g. `rocep1s0f0,roceP2p1s0f0` | Which RDMA devices to use (both rails) |
| `NCCL_IB_MERGE_NICS` | `1` | Treat the two rails as one faster link |
| `NCCL_IB_GID_INDEX` | `3` | The RoCE v2 IPv4 identity from §4.3 |
| `NCCL_IB_TC` | `106` | Traffic class: the packet priority on the link |
| `NCCL_SOCKET_IFNAME`, `GLOO_SOCKET_IFNAME` | the cable's netdev | Where startup and control traffic goes. It must be the cable, never Wi-Fi or the LAN |
| `NCCL_NET_PLUGIN` | `none` | Use NCCL's built-in RDMA transport |
| `VLLM_ENABLE_ROCE_ALLREDUCE` | `1` | vLLM's own fast all-reduce over RoCE for small messages (§1.7: they're all small) |
| `VLLM_HOST_IP` | the cable IP | The address this rank advertises to the other |

The launcher detects the interface and device names (the first interface with
an IPv4 address on an active RDMA port). If it picks wrong, override it with
`HEAD_IFNAME`, `WORKER_IFNAME`, `HEAD_IP`, `WORKER_IP`, `HEAD_HCAS` and
`WORKER_HCAS`.

**vLLM settings** (`vllm serve`):

| Flag | Meaning |
|---|---|
| `/model --served-model-name deepseek-v4.1-flash` | The model name clients must send |
| `--tensor-parallel-size 2 --nnodes 2` | Split every layer across two GPUs on two machines (§1.7) |
| `--node-rank 0` / `--node-rank 1 --headless` | Head with the API, or worker with no API |
| `--master-addr <head-10.20-ip> --master-port 29655` | Where the worker finds the head |
| `--tokenizer-mode deepseek_v41` | DeepSeek's prompt encoding (§1.8) |
| `--kv-cache-dtype fp8` | KV cache in 8-bit, half the memory (§1.6) |
| `--kv-cache-memory-bytes 2700000000` | Fixed 2.7 GB KV budget per Spark, about 2M tokens |
| `--gpu-memory-utilization 0.88` | Share of memory vLLM may plan for |
| `--max-model-len 262144` | Longest single request: prompt plus answer |
| `--max-num-seqs 2` | At most 2 requests at once; others queue |
| `--max-num-batched-tokens 2048 --enable-chunked-prefill` | Long prompts are processed in 2,048-token chunks, so a big prompt doesn't block the other request |
| `--enable-prefix-caching` | Reuse already-processed conversation prefixes (§1.6) |
| `--async-scheduling` | Plan the next step while the GPU runs the current one |
| `--attention-backend B12X --linear-backend b12x --moe-backend b12x` | The GB10-specific kernels in this image |
| `--engram-config '{"table_memory":"disk","cpu_offload":false,...}'` | Engram tables read from local NVMe (§1.4) |
| `--speculative-config '{"method":"dspark","num_speculative_tokens":7,...}'` | Speculative decoding with up to 7 drafted tokens (§1.5) |
| `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY",...}'` | Pre-records the GPU work for decoding, so each step launches faster |
| `--safetensors-load-strategy lazy` | Load weights as they're needed, which keeps the memory peak low at startup |
| `--reasoning-parser deepseek_v41` | Thinking goes to a separate field (§1.8) |
| `--tool-call-parser deepseek_v41 --enable-auto-tool-choice` | OpenAI-style tool calls (§1.8) |
| `--api-key <key>` | Requests must send `Authorization: Bearer <key>` |
| `--enable-force-include-usage` | Token counts in every response, streamed ones included |
| `--host 0.0.0.0 --port 8000` | Listen on all interfaces, so the benchmark PC can reach it over the LAN |

---

## 9. Step 7: test the server

On the **head**:

```bash
curl -s http://127.0.0.1:8000/v1/models -H "Authorization: Bearer $(cat ~/dsv41/api_key)"
```

The answer must list `deepseek-v4.1-flash`.

**A short answer with thinking off:**

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -H "Authorization: Bearer $(cat ~/dsv41/api_key)" -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"What is 19 + 23?"}],"max_tokens":64,"chat_template_kwargs":{"thinking":false}}'
```

**Thinking on.** The reasoning must arrive in a separate field, not inside
`content`:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -H "Authorization: Bearer $(cat ~/dsv41/api_key)" -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Is 221 prime?"}],"max_tokens":4096}'
```

**A tool call.** Expect `"finish_reason":"tool_calls"` and a `tool_calls`
entry:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -H "Authorization: Bearer $(cat ~/dsv41/api_key)" -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"What is the weather in Paris?"}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":"auto","max_tokens":2048}'
```

The repository also ships ready-made checks:

```bash
python3 scripts/smoke.py http://127.0.0.1:8000
```

```bash
python3 scripts/bench.py --out bench.json --conc 1 2
```

**Expected speed:**
- about 2,000 tok/s reading prompts (prefill);
- about 40 tok/s writing code and 29 tok/s writing prose, with one request;
- about 60 tok/s in total with two requests.

These are the repository's figures, measured on an earlier image.

---

## 10. Step 8: connect the benchmark harness

On the **benchmark PC** (x86; the harness doesn't run on the Sparks):

**1. Check the PC can reach the head over the LAN.** Use the head's LAN IP:
the 10.20 addresses exist only on the cable, and `spark-01` doesn't resolve
unless your network's DNS knows it.

```bash
curl -s http://<head-lan-ip>:8000/v1/models -H "Authorization: Bearer <key>"
```

**2. In `.env`,** set `SPARK_API_KEY` to the key from the head's
`~/dsv41/api_key`.

**3. In [config/models.yaml](../config/models.yaml),** the Spark entry must
match the server:

```yaml
deepseek-4.1-flash-spark:
  model: openai-api/spark/deepseek-v4.1-flash   # = --served-model-name
  base_url: http://<head-lan-ip>:8000/v1
  api_key_env: SPARK_API_KEY
  config: {max_tokens: 32768, temperature: 1.0, timeout: 3600}
  max_connections: 2                            # = --max-num-seqs
```

Why `max_connections: 2`: more connections only make requests wait in the
server's queue. Waiting requests can hit the timeout and get retried, which
wastes time.

**4. Pilot, a few questions per benchmark:**

```bash
docker compose run --rm bench run -m deepseek-4.1-flash-spark -b all --limit 5 --run-name spark-pilot
```

**5. Look at the results:**

```bash
docker compose run --rm bench report
```

In the viewer, check that answers have no thinking text mixed in, and that τ²
and GDPval transcripts contain real tool calls.

**How long a full run takes.** At ~60 tok/s for the two requests together,
the ~94M output tokens of a full run, plus prompt reading (README, "Cost and
time"), take about **19 days**. With three or four Sparks, or a lighter suite (fewer benchmarks,
or `--limit`), it is shorter.

---

## 11. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Worker waits forever at startup, or NCCL error `local GID ::` | Wrong GID index, or the wrong/uncabled RDMA device | `show_gids`; set `NCCL_IB_GID_INDEX=3` and the HCA that `ibdev2netdev` shows Up |
| NCCL falls back to sockets; ~5–15 tok/s | RDMA not in use | Check `NCCL_IB_DISABLE=0`, `--privileged`, `--ulimit memlock=-1`; check `ibstatus` |
| Startup traffic goes over Wi-Fi or the LAN | Wrong `*_SOCKET_IFNAME` | Set `HEAD_IFNAME` / `WORKER_IFNAME` to the cable's netdev |
| Spark freezes, then reboots by itself | Shared memory exhausted (§5) | Run `memguard.sh`; lower `KV_BYTES` / `GPU_UTIL`; stop other services |
| `missing ...model-00005-of-00006.safetensors` | Engram parts not reassembled | Re-run `scripts/download.sh` |
| First request times out | Startup or compilation still running | Wait for "Application startup complete" in `logs r0`; the first start is ~12 min |
| Garbage or NaN output after changing the image | Stale compiled-kernel caches | Clear the launcher's cache directory and restart |
| One Spark much slower than the other | Different driver/firmware, or the GPU stuck at a low clock | §3; check `nvidia-smi -q -d CLOCK`. One user cleared a stuck low clock by unplugging the Spark's power for 30–60 s (a reboot didn't clear it) |
| Speed drops after many hours | Reported on GB10 after ~15 h of uptime | Restart the server |
| Answers contain the thinking text | Reasoning parser missing | `--reasoning-parser deepseek_v41` |
| τ²-bench / GDPval score ~0 | Tool-call parser missing | `--tool-call-parser deepseek_v41 --enable-auto-tool-choice` |

---

## Sources

**Spark setup:**
- NVIDIA: [Connect multiple DGX Sparks](https://build.nvidia.com/spark/connect-multiple-sparks)
- NVIDIA: [vLLM across DGX Sparks](https://build.nvidia.com/spark/vllm-cluster)
- [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker): `setup-cluster.sh`

**The model:**
- vLLM: [DeepSeek-V4.1-Flash recipe](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash): sizes, Engram, flags, thinking
- Hugging Face: [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)

**The two-Spark recipe this guide follows:**
- [0xSero/DeepSeek-V4.1-Flash-Two-Sparks](https://github.com/0xSero/DeepSeek-V4.1-Flash-Two-Sparks) and
  [its checkpoint](https://huggingface.co/0xSero/DeepSeek-V4.1-Flash-Spark)

**Other setups compared in §0:**
- [MiaAI-Lab/DeepSeek-v4.1-Flash-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-DGX-Sparks): 3–4 Sparks, memory table
- [tonyd2wild/DeepSeek-V4.1-Flash-TP2-and-TP4-DGX-Sparks](https://github.com/tonyd2wild/DeepSeek-V4.1-Flash-TP2-and-TP4-DGX-Sparks): TensorFold and vLLM lanes, GB10 gotchas
- [antirez/ds4](https://github.com/antirez/ds4)
