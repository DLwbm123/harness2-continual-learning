"""Reuse the benchmark payload, scoring, prompt and all learned branches from the 4B experiment."""
from pathlib import Path
import runpy
import shutil
import sys

def prepare(source, target):
    here=Path(__file__).resolve().parent
    prev=here.parent/'phase300'
    runpy.run_path(str(prev/'stage.py'))['stage'](source,target)
    for name in ('experiment.py','slow.py'):
        shutil.copyfile(prev/name,target/name)
    shutil.copyfile(prev/'player.py',target/'previous.py')
    shutil.copyfile(here/'player.py',target/'player.py')
    for name in ('start.sh','guard.py','run_stage.py'):
        text=(prev/name).read_text().replace('trial300','trial301')
        text=text.replace('MIN_FREE=20000','MIN_FREE=50000').replace('free>20000','free>50000')
        if name=='start.sh':
            flags="""export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V1=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_CONFIG_ROOT="$HOME/config/v" VLLM_CACHE_ROOT="$HOME/cache/v"
export VLLM_RPC_BASE_PATH="$TMPDIR" NUMBA_CACHE_DIR="$HOME/cache/numba"
"""
            text=text.replace('export GPU_INDEX=',flags+'export GPU_INDEX=')
        (target/name).write_text(text)
    assert (target/'previous.py').exists()

if __name__=='__main__':
    prepare(Path(sys.argv[1]),Path(sys.argv[2]))
