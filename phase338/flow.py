"""Check support before fitting. Freeze all adapters before opening development."""
from io328 import *
import subprocess
from analyze import analyze
os.environ.update(VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
    VLLM_USE_V1='1',VLLM_HOST_IP='127.0.0.1',VLLM_PORT=str(44800+int(os.environ['CUDA_VISIBLE_DEVICES'])),
    VLLM_CACHE_ROOT=str(Path('cache/engine').resolve()), VLLM_CONFIG_ROOT=str(Path('cache/cfg').resolve()))

def run(script):
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu in list('01234567')
    while True:
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
                 '--format=csv,noheader,nounits'],text=True))
        if free>=30000:break
        log('waiting',free)
        time.sleep(65)
    log('launch',script,free)
    subprocess.run(['./runenv/bin/python','-Bu',script+'.py'],check=True)





if __name__=='__main__':
    if not Path('sealed').exists():save('sealed',dict(at=time.time()))
    if not all(out(k).exists() for k in 'JTHB'):run('sample')
    arms={k:read(out(k)) for k in 'JTHB'}
    result=analyze(arms)
    save(out('report'),dict(previous=read(out('previous')),arms=arms,summary=result))
    log('complete',result)
