#!/usr/bin/env bash
# Read-only health check: is this checkout + Docker setup worth driving?
# Usage: .claude/skills/verify-model-benchmark/scripts/doctor.sh
# Exit 0 = healthy. Prints one line per check.
set -u
cd "$(dirname "$0")/../../../.."
fail=0
ok()   { echo "OK    $*"; }
bad()  { echo "FAIL  $*"; fail=1; }
warn() { echo "WARN  $*"; }

[ -f docker-compose.yml ] && ok "project root: $PWD" || bad "not in project root ($PWD)"
docker info >/dev/null 2>&1 && ok "docker daemon reachable" || bad "docker daemon not reachable"
docker image inspect model-benchmark:latest >/dev/null 2>&1 \
  && ok "image model-benchmark:latest built $(docker image inspect -f '{{.Created}}' model-benchmark:latest | cut -c1-19)" \
  || bad "image missing: run 'docker compose build'"
[ -f .env ] && ok ".env present" || bad ".env missing: cp .env.example .env"
if [ -f .env ] && grep -qE '^HF_TOKEN=.+' .env; then ok "HF_TOKEN set (hle, livecodebench_pro usable)"; \
  else warn "HF_TOKEN empty: hle and livecodebench_pro will fail (gated datasets)"; fi

out=$(docker compose run --rm -T bench list 2>/dev/null)
if echo "$out" | grep -q '^  mock '; then ok "bench list runs; 'mock' model configured"; \
  else bad "bench list failed or no 'mock' model in config/models.yaml"; fi
echo "$out" | grep -q 'inspect_evals [0-9]' && ok "$(echo "$out" | grep -o 'inspect_evals [0-9.]*: [0-9]* tasks')"

vers=$(docker compose run --rm -T --entrypoint sh bench -c 'docker version -f "{{.Server.Version}}" && harbor --version 2>/dev/null | tail -1' 2>/dev/null)
[ -n "$vers" ] && ok "socket + harbor inside container: $(echo $vers | tr '\n' ' ')" || bad "container cannot reach docker socket"

left=$(docker ps --filter "label=com.docker.compose.project" --format '{{.Label "com.docker.compose.project"}}' | grep -c '^inspect-' || true)
[ "$left" = "0" ] && ok "no leftover Inspect sandboxes" || warn "$left Inspect sandbox container(s) running (another run, or a killed one)"
exit $fail
