#!/bin/bash
set -e
umask 077
source ./env.sh
folder=trial292
export PYTHONPATH="$PWD/$folder/deps:$PWD/$folder"
export TMPDIR="$PWD/$folder/tmp" HOME="$PWD/$folder" PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONHASHSEED=29217 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$HOME/cache" XDG_CACHE_HOME="$HOME/cache"
export TORCH_HOME="$HOME/cache/torch" TRITON_CACHE_DIR="$HOME/cache/triton" TORCHINDUCTOR_CACHE_DIR="$HOME/cache/inductor" CUDA_CACHE_PATH="$HOME/cache/cu"
export GPU_INDEX=7 MIN_FREE=42000 EXPECTED_BYTES=4000000000
export SERIES_DEADLINE=$(cat trial292/deadline)
export BUDGET_SECONDS=$((SERIES_DEADLINE - $(date +%s) - 8))
test "$BUDGET_SECONDS" -gt 180
ulimit -c 0
set +e
python -u trial292/guard.py trial292
rc=$?
echo "$rc" > "trial292/exit$1"
exit "$rc"
