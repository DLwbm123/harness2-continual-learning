"""Guarded, resumable stage order. There is one actor or one learner at a time."""
from io328 import *
import subprocess
from goals import ARMS
from measure import collect

gpu=os.environ['CUDA_VISIBLE_DEVICES']
assert gpu in list('01234567')
os.environ.update(VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
    VLLM_USE_V1='1',VLLM_HOST_IP='127.0.0.1',VLLM_PORT=str(45010+int(gpu)),
    VLLM_CACHE_ROOT=str(Path('cache/engine').resolve()),VLLM_CONFIG_ROOT=str(Path('cache/cfg').resolve()),
    PARALLEL='96',BUFFER_MIB='16384',BATCH_MAX='8192')

def run(file,index):
    while True:
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
                 '--format=csv,noheader,nounits'],text=True))
        if free>=46000:break
        log('waiting for memory',free)
        time.sleep(90)
    save('job.json',index)
    log('launch',file,index,free)
    subprocess.run(['./runenv/bin/python','-Bu',file+'.py'],check=True)

def ready(net):
    root=Path(weights(net))
    return all((root/p).is_file() for p in ('stats.json','state.pt','adapter_model.safetensors'))


def main():
    if not out('selection').is_file():run('sample','prepare')
    if not read(out('selection'))['ready']:
        save(out('report'),dict(stage='not_enough',selection=read(out('selection'))))
        log('insufficient paired evidence')
        return
    if not all(ready(k) for k in ARMS):run('update','fit')
    assert all(ready(k) for k in ARMS)
    if not Path('sealed').is_file():save('sealed',dict(at=time.time(),models=ARMS))
    if not all(out('test'+k).is_file() for k in ARMS):run('sample','check')
    z=collect()
    save(out('report'),z)
    log('complete',z['gate'])

if __name__=='__main__':main()
