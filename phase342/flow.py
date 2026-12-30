"""Single process group, one accelerator worker, a single public environment worker."""
from io328 import *
import subprocess
from measure import summarize
gpu=os.environ['CUDA_VISIBLE_DEVICES']
assert gpu in list('01234567')
os.environ.update(VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
    VLLM_USE_V1='1',VLLM_HOST_IP='127.0.0.1',VLLM_PORT=str(44950+int(gpu)),
    VLLM_CACHE_ROOT=str(Path('cache/engine').resolve()),VLLM_CONFIG_ROOT=str(Path('cache/cfg').resolve()),
    PARALLEL='96',BUFFER_MIB='16384',BATCH_MAX='8192')
while True:
    free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
        '--format=csv,noheader,nounits'],text=True))
    if free>=46000:break
    log('waiting',free)
    time.sleep(90)
log('launch',free)
if not Path('sealed').exists():
    subprocess.run(['./runenv/bin/python','-Bu','sample.py'],check=True)
    assert all(out(str(block)+'all').exists() for block in range(2))
    save('sealed',dict(time=int(time.time()),count=324))
z=summarize()
save(out('report'),z)
log('complete',z['gate'])
