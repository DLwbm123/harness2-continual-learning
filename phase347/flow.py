"""Guarded, resumable stage order. There is one actor or one learner at a time."""
from io328 import *
import subprocess
from experience import ARMS
from measure import summarize

gpu=os.environ['CUDA_VISIBLE_DEVICES']
assert gpu in list('01234567')
os.environ.update(VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
    VLLM_USE_V1='1',VLLM_HOST_IP='127.0.0.1',VLLM_PORT=str(45000+int(gpu)),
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
    assert all(ready(k) for k in ARMS if k!='I4')
    for j in range(1,5):
        key='I'+str(j)
        before='I'+str(j-1)
        data=out('group'+key)
        assert ready(before)
        if not data.is_file():
            assert not Path('sealed').exists()
            run('sample',j)
        if not ready(key):
            assert not Path('sealed').exists()
            job=dict(src=weights(before),dst=weights(key),data=str(data),mode='plain')
            save('request.json',dict(jobs=[job]))
            run('learn',j)
        assert ready(key)
        log('cycle',j)
    assert all(ready(k) for k in ARMS)
    if not Path('sealed').is_file():save('sealed',dict(at=time.time(),nets=ARMS))
    if not Path('evaluated').is_file():run('sample','check')
    if not out('grade').is_file():
        subprocess.run(['./simenv/bin/python','-Bu','grade.py'],check=True,
                       env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
    z=summarize()
    save(out('report'),z)
    log('complete',z['gate'])

if __name__=='__main__':main()
