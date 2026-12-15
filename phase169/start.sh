#!/bin/bash
set -e
umask 077
source ./env.sh
job=trial$1
test ! -e "$job/exit1"
test ! -e "$job/budget.json"
export GPU_INDEX=2 MIN_FREE=$2 EXPECTED_BYTES=$3
export SERIES_DEADLINE=$(cat trial169/deadline)
export BUDGET_SECONDS=$(( SERIES_DEADLINE - $(date +%s) - 8 ))
test "$BUDGET_SECONDS" -gt 60
set +e
python -u trial169/guard.py "$job"
rc=$?
echo "$rc" > "$job/exit1"
exit "$rc"
