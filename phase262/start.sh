#!/bin/bash
set -e
umask 077
source ./env.sh
export PYTHONPATH="$PWD/trial262:$PWD/trial262/lib:$PYTHONPATH"
export HOME="$PWD/trial262"
export PYTHONHASHSEED=17
job=trial$1
test ! -e "$job/exit1"
test ! -e "$job/budget.json"
export GPU_INDEX=7 MIN_FREE=60000 EXPECTED_BYTES=3000000000
export SERIES_DEADLINE=$(cat trial262/deadline)
export BUDGET_SECONDS=$(( SERIES_DEADLINE - $(date +%s) - 12 ))
test "$BUDGET_SECONDS" -gt 90
set +e
python -u trial262/guard.py "$job"
rc=$?
echo "$rc" > "$job/exit1"
exit "$rc"
