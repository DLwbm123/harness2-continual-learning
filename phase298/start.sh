#!/bin/bash
set -e
umask 077
source ./env.sh
folder=trial298
export PYTHONPATH="$PWD/$folder:$PWD/trial262:$PWD/trial125:$PWD/trial297"
export TMPDIR="$PWD/$folder/tmp" HOME="$PWD/$folder" PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONHASHSEED=29317 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$HOME/cache" XDG_CACHE_HOME="$HOME/cache"
export TORCH_HOME="$HOME/cache/torch" TRITON_CACHE_DIR="$HOME/cache/triton" TORCHINDUCTOR_CACHE_DIR="$HOME/cache/inductor" CUDA_CACHE_PATH="$HOME/cache/cu"
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V1=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_CONFIG_ROOT="$HOME/config/v"
export VLLM_CACHE_ROOT="$HOME/cache/v" VLLM_RPC_BASE_PATH="$TMPDIR" NUMBA_CACHE_DIR="$HOME/cache/numba"
export XDG_CONFIG_HOME="$HOME/config" XDG_DATA_HOME="$HOME/cache/data" XDG_STATE_HOME="$HOME/cache/state" MPLCONFIGDIR="$HOME/cache/mpl"
export CUDA_MODULE_LOADING=LAZY
export GPU_INDEX=7 MIN_FREE=55500 EXPECTED_BYTES=4000000000
export SERIES_DEADLINE=$(cat trial298/deadline)
export BUDGET_SECONDS=$((SERIES_DEADLINE - $(date +%s) - 8))
test "$BUDGET_SECONDS" -gt 180
ulimit -c 0
set +e
python -u trial298/guard.py trial298
rc=$?
echo "$rc" > "trial298/exit$1"
exit "$rc"
