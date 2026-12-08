#!/usr/bin/env bash
# Run the judge-credit property checks inside the benchmark image.
# Usage: verification/judge_credit/run.sh [--deep] [--exclude-known] [extra pytest args]
#   --deep           5,000 random cases per property instead of 300 seeded ones
#   --exclude-known  skip the two open findings' patterns, to see new breaks
set -u
cd "$(dirname "$0")/../.."
profile=default; exclude=0
while [ $# -gt 0 ]; do
  case "$1" in
    --deep) profile=deep; shift ;;
    --exclude-known) exclude=1; shift ;;
    *) break ;;
  esac
done
exec docker compose run --rm -T -e HYPOTHESIS_PROFILE=$profile -e EXCLUDE_KNOWN=$exclude -e HYPOTHESIS_STORAGE_DIRECTORY=/tmp/hypothesis --entrypoint python bench \
  -m pytest -q -p no:cacheprovider verification/judge_credit "$@"
