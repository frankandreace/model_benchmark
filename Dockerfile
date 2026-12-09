# Benchmark runner: Inspect AI + inspect_evals, plus Harbor (Terminal-Bench's
# harness), with the Docker CLI so sandboxed benchmarks can start their
# containers on the host Docker daemon through the mounted socket.

# LABBench2's own graders (seqqa2 validators and the cloning simulator, whose
# PCR step is a small Go program), pinned to one commit of the official repo.
FROM golang:1.25-bookworm AS labbench2
ARG LABBENCH2_COMMIT=5eafca562b9f162ff6074197396858a363083936
RUN git clone https://github.com/EdisonScientific/labbench2 /opt/labbench2 \
 && git -C /opt/labbench2 checkout ${LABBENCH2_COMMIT} \
 && cd /opt/labbench2/src/labbench2/cloning/_go/src \
 && CGO_ENABLED=0 go build -o ../bin/primers-linux-$(go env GOARCH) primers.go \
 && rm -rf /opt/labbench2/.git

FROM python:3.12-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git gnupg \
 && install -m 0755 -d /etc/apt/keyrings \
 && curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc \
 && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/debian bookworm stable" \
      > /etc/apt/sources.list.d/docker.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends docker-ce-cli docker-compose-plugin docker-buildx-plugin \
 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.8.4 /uv /usr/local/bin/uv

# Leave empty to get the latest releases (new benchmarks appear there).
# Pin (e.g. "==0.30.0") for a comparison campaign so every model sees the
# exact same benchmark code.
ARG INSPECT_EVALS_VERSION=""
ARG HARBOR_VERSION=""
RUN uv pip install --system --no-cache \
      "inspect_evals[gdpval]${INSPECT_EVALS_VERSION}" \
      inspect_ai \
      openai anthropic google-genai \
      "markitdown[docx,xlsx,pptx,pdf]" \
      pyyaml pandas tabulate

# Property checks for the harness's own scorers (verification/, run by the
# formal-verify-judge-credit skill). Pinned so results are reproducible.
RUN uv pip install --system --no-cache hypothesis==6.170.33 pytest==9.2.0

# Score charts written by `bench report`.
RUN uv pip install --system --no-cache matplotlib

# LABBench2 graders. --no-deps: its harness extras would downgrade the
# provider SDKs Inspect uses; the graders need only these.
COPY --from=labbench2 /opt/labbench2 /opt/labbench2
RUN uv pip install --system --no-cache --no-deps -e /opt/labbench2 \
 && uv pip install --system --no-cache biopython pyahocorasick rapidfuzz primer3-py scipy filelock pydantic-ai-slim pydantic-evals

# Harbor (Terminal-Bench) gets its own venv so its dependencies can't clash
# with Inspect's.
ENV UV_TOOL_DIR=/opt/uv-tools UV_TOOL_BIN_DIR=/usr/local/bin
RUN uv tool install --no-cache "harbor${HARBOR_VERSION}"

ENV HF_HOME=/cache/hf \
    INSPECT_LOG_DIR=logs \
    PYTHONUNBUFFERED=1

ENTRYPOINT ["python", "-m", "bench"]
CMD ["--help"]
