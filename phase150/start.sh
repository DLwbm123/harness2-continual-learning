#!/bin/bash
umask 077
source ./env.sh || exit 1
job=trial$1
case "$1" in
  150) export MIN_FREE=63000 EXPECTED_BYTES=670000000 ;;
  151) export MIN_FREE=16500 EXPECTED_BYTES=45000000 ;;
  152) export MIN_FREE=63000 EXPECTED_BYTES=5000000 ;;
  *) exit 9 ;;
esac
export GPU_INDEX=2 SERIES_DEADLINE=$(cat trial150/deadline)
export BUDGET_SECONDS=$(( SERIES_DEADLINE - $(date +%s) - 8 ))
test "$BUDGET_SECONDS" -gt 60 || exit 11
python -u trial64/control.py "$job"
rc=$?
echo "$rc" > "$job/exit1"
exit "$rc"
