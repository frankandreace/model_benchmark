#!/usr/bin/env bash
# Run one `bench` subcommand inside the container and record proof.
# Usage: drive.sh <run-id> <label> -- <bench args...>
#   e.g. drive.sh v1 arc-dry -- run -m mock -j mock -b arc_agi_2 --limit 1 --run-name verify-v1
# Writes verify-artifacts/<run-id>/<label>.{cmd,out,exit}. Exit code = the command's.
set -u
cd "$(dirname "$0")/../../../.."
run_id=$1; label=$2; shift 2; [ "${1:-}" = "--" ] && shift
dir="verify-artifacts/$run_id"; mkdir -p "$dir"
echo "docker compose run --rm -T bench $*" > "$dir/$label.cmd"
docker compose run --rm -T bench "$@" > "$dir/$label.out" 2>&1
rc=$?
echo "$rc" > "$dir/$label.exit"
grep -v -E '^ ?Container |^#' "$dir/$label.out" | tail -25
echo "--- exit $rc  (full transcript: $dir/$label.out)"
exit $rc
