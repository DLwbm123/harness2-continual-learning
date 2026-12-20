#!/bin/bash
set -e
umask 077
source ./env.sh
folder=trial300
export PYTHONPATH="$PWD/$folder"
export TMPDIR="$PWD/$folder/tmp" HOME="$PWD/$folder" PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$HOME/cache" XDG_CACHE_HOME="$HOME/cache"
export TORCH_HOME="$HOME/cache/torch" TRITON_CACHE_DIR="$HOME/cache/triton" TORCHINDUCTOR_CACHE_DIR="$HOME/cache/inductor" CUDA_CACHE_PATH="$HOME/cache/cu"
export XDG_CONFIG_HOME="$HOME/config" XDG_DATA_HOME="$HOME/cache/data" XDG_STATE_HOME="$HOME/cache/state" MPLCONFIGDIR="$HOME/cache/mpl"
export CUDA_MODULE_LOADING=LAZY HF_HUB_DISABLE_XET=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONNOUSERSITE=1
export GPU_INDEX=4 MIN_FREE=20000 EXPECTED_BYTES=2000000000
export SERIES_DEADLINE=$(cat trial300/deadline)
export BUDGET_SECONDS=$((SERIES_DEADLINE - $(date +%s) - 8))
test "$BUDGET_SECONDS" -gt 180
ulimit -c 0
set +e
python -u trial300/guard.py trial300
rc=$?
echo "$rc" > "trial300/exit$1"
exit "$rc"
