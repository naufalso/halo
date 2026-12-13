#!/bin/bash
# Replace rows of a finished run by the rows of a retry run (same item ids, same seed) without model calls.
# Usage: stage5_merge_retry.sh <main_pred.jsonl> <retry_pred.jsonl>   (jq only; keeps main as <main>.pre_retry.bak)
set -euo pipefail
main=$1; retry=$2
[ -f "$main.pre_retry.bak" ] || cp "$main" "$main.pre_retry.bak"
jq -c --slurpfile r "$retry" '($r | map({key:.id, value:.}) | from_entries) as $m | if $m[.id] != null then $m[.id] else . end' "$main.pre_retry.bak" > "$main.tmp"
mv "$main.tmp" "$main"
echo "merged $(wc -l < "$retry") retry rows into $main ($(wc -l < "$main") rows)"
