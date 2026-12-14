#!/bin/bash
umask 077
source ./env.sh
export GPU_INDEX=2 SERIES_DEADLINE=$(cat trial127/deadline)
export MIN_FREE=11500 EXPECTED_BYTES=260000000
export BUDGET_SECONDS=$(( SERIES_DEADLINE - $(date +%s) - 8 ))
test "$BUDGET_SECONDS" -gt 60 || exit 10
python -u trial64/control.py trial127
code=$?
echo "$code" > trial127/exit1
exit "$code"
