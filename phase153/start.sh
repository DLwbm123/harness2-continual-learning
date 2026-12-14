#!/bin/bash
umask 077
source ./env.sh || exit 10
job=trial$1
case "$1" in
  153|154|155|156) export MIN_FREE=20000 EXPECTED_BYTES=100000000 ;;
  *) export MIN_FREE=65000 EXPECTED_BYTES=2000000000 ;;
esac
export GPU_INDEX=2 SERIES_DEADLINE=$(cat trial153/deadline)
export BUDGET_SECONDS=$(( SERIES_DEADLINE - $(date +%s) - 8 ))
test "$BUDGET_SECONDS" -gt 60 || exit 11
python -u trial153/guard.py "$job"
rc=$?
echo "$rc" > "$job/exit1"
exit "$rc"
