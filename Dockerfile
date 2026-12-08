# Benchmark runner: Inspect AI + inspect_evals, plus Harbor (Terminal-Bench's
# harness), with the Docker CLI so sandboxed benchmarks can start their
# containers on the host Docker daemon through the mounted socket.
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

# Harbor (Terminal-Bench) gets its own venv so its dependencies can't clash
# with Inspect's.
ENV UV_TOOL_DIR=/opt/uv-tools UV_TOOL_BIN_DIR=/usr/local/bin
RUN uv tool install --no-cache "harbor${HARBOR_VERSION}"

ENV HF_HOME=/cache/hf \
    INSPECT_LOG_DIR=logs \
    PYTHONUNBUFFERED=1

ENTRYPOINT ["python", "-m", "bench"]
CMD ["--help"]
