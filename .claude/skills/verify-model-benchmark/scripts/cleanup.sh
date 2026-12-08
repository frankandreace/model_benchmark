#!/usr/bin/env bash
# Remove what one verification run created, keep its proof.
# Usage: cleanup.sh <run-id>
#   - deletes logs/verify-<run-id>/ (after copying its summary into the artifacts)
#   - stops the viewer container this run started (name verify-viewer-<run-id>)
#   - leaves verify-artifacts/<run-id>/ in place
set -u
cd "$(dirname "$0")/../../../.."
run_id=$1
art="verify-artifacts/$run_id"; mkdir -p "$art"
if [ -d "logs/verify-$run_id" ]; then
  find "logs/verify-$run_id" -name '*.eval' -printf '%P\n' > "$art/eval-logs.txt"
  # Logs are written by the root container; delete through it.
  docker compose run --rm -T --entrypoint rm bench -rf "logs/verify-$run_id" >/dev/null 2>&1
fi
docker rm -f "verify-viewer-$run_id" >/dev/null 2>&1 || true
[ -d "logs/verify-$run_id" ] && echo "FAIL  logs/verify-$run_id still present" || echo "OK    logs/verify-$run_id removed"
ls "$art" >/dev/null 2>&1 && echo "OK    evidence kept in $art: $(ls "$art" | tr '\n' ' ')"
