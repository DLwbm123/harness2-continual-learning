#!/bin/bash
umask 077
source ./env.sh
case "$1" in
  146|149) export MIN_FREE=63000 EXPECTED_BYTES=170000000 ;;
  147|148) export MIN_FREE=11500 EXPECTED_BYTES=140000000 ;;
  *) exit 13 ;;
esac
job=trial$1
export GPU_INDEX=2 SERIES_DEADLINE=$(cat "$job"/deadline)
export BUDGET_SECONDS=$(( SERIES_DEADLINE - $(date +%s) - 8 ))
test "$BUDGET_SECONDS" -gt 60 || exit 10
python -u trial64/control.py "$job"
code=$?
echo "$code" > "$job"/exit1
exit "$code"
