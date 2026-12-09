#!/usr/bin/env bash
# End-to-end accuracy check of the report's tokens and timing.
# Starts a fake model server with a known delay inside the bench container,
# runs two real benchmarks against it (one plain, one judge-graded), builds
# the report, and compares every question's numbers to the known values.
# Usage: verification/timing/run.sh [delay_seconds]   (default 0.5)
set -u
cd "$(dirname "$0")/../.."
delay=${1:-0.5}
id=$(date +%H%M%S)
docker compose run --rm -T -e PROBE_API_KEY=probe --entrypoint bash bench -c "
  set -e
  python verification/timing/fake_server.py 8765 $delay &
  sleep 1
  python -m bench run -m timing-probe -j timing-probe -b arc_agi_2,imo_answerbench --limit 4 --run-name verify-timing-$id > /dev/null 2>&1 || true
  python -m bench report --log-dir logs/verify-timing-$id --out verify-artifacts/timing-$id/summary.csv > verify-artifacts/timing-$id.report.txt 2>&1
  rc=0; python verification/timing/check.py verify-artifacts/timing-$id/per_question.csv $delay || rc=\$?
  chown -R \$(stat -c %u:%g .) verify-artifacts
  exit \$rc
"
rc=$?
docker compose run --rm -T --entrypoint rm bench -rf "logs/verify-timing-$id" > /dev/null 2>&1
echo "report: verify-artifacts/timing-$id.report.txt   per question: verify-artifacts/timing-$id/per_question.csv"
exit $rc
