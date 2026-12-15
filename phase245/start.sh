#!/bin/bash
set -e
umask 077
source ./env.sh
export PYTHONPATH="$PWD/trial245:$PYTHONPATH"
job=trial$1
test ! -e "$job/exit1"
test ! -e "$job/budget.json"
export GPU_INDEX=2 MIN_FREE=60000 EXPECTED_BYTES=1000000000
export SERIES_DEADLINE=$(cat trial245/deadline)
export BUDGET_SECONDS=$(( SERIES_DEADLINE - $(date +%s) - 12 ))
test "$BUDGET_SECONDS" -gt 90
set +e
python -u trial245/guard.py "$job"
rc=$?
echo "$rc" > "$job/exit1"
exit "$rc"
