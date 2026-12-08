#!/usr/bin/env bash
# Run the judge-credit property checks inside the benchmark image.
# Usage: verification/judge_credit/run.sh [--deep] [extra pytest args]
#   --deep           5,000 random cases per property instead of 300 seeded ones
set -u
cd "$(dirname "$0")/../.."
profile=default
while [ $# -gt 0 ]; do
  case "$1" in
    --deep) profile=deep; shift ;;
    *) break ;;
  esac
done
exec docker compose run --rm -T -e HYPOTHESIS_PROFILE=$profile -e HYPOTHESIS_STORAGE_DIRECTORY=/tmp/hypothesis --entrypoint python bench \
  -m pytest -q -p no:cacheprovider verification/judge_credit "$@"
