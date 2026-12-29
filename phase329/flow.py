"""Single-card counterfactual search probe, isolated from task verdicts."""
from io328 import *
import subprocess
assert Path('../trial328/guard.exit').read_text().strip()=='0'
os.environ.update(VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
    VLLM_USE_V1='1', VLLM_HOST_IP='127.0.0.1', VLLM_PORT=str(44790+int(os.environ['CUDA_VISIBLE_DEVICES'])),
    VLLM_CACHE_ROOT=str(Path('cache/engine').resolve()), VLLM_CONFIG_ROOT=str(Path('cache/cfg').resolve()))
g=os.environ['CUDA_VISIBLE_DEVICES']
assert g in list('01234567')
while True:
    free=int(subprocess.check_output(['nvidia-smi','-i',g,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
    if free>=30000:break
    log('waiting',free)
    time.sleep(75)
subprocess.run(['./runenv/bin/python','-Bu','sample.py'],check=True)
subprocess.run(['./runenv/bin/python','-Bu','analyze.py'],check=True)
log('complete')
