"""Run one learner or one rollout engine at any time, using the existing wall and storage guard."""
from io328 import *
import subprocess
from measure import collect
from schedule import TRAIN,arms,path,label,ROUNDS

gpu=os.environ['CUDA_VISIBLE_DEVICES']
assert gpu in list('01234567')
os.environ.update(VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
    VLLM_USE_V1='1',VLLM_HOST_IP='127.0.0.1',VLLM_PORT=str(45100+int(gpu)),
    VLLM_CACHE_ROOT=str(Path('cache/engine').resolve()),VLLM_CONFIG_ROOT=str(Path('cache/cfg').resolve()),
    PARALLEL='96',BUFFER_MIB='16384',BATCH_MAX='8192',TOKENIZERS_PARALLELISM='false')

def run(file,job):
    while True:
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
                 '--format=csv,noheader,nounits'],text=True))
        if free>=46000:break
        log('waiting for memory',free)
        time.sleep(90)
    save('job.json',job)
    log('launch',file,job,free)
    subprocess.run(['./runenv/bin/python','-Bu',file+'.py'],check=True)

def ready(tag):
    return all((Path(weights(tag))/u).is_file()for u in ('stats.json','state.pt','adapter_model.safetensors'))

def main():
    roster=arms()
    for n in range(1,ROUNDS+1):
        if not out('teachers').exists()or (read(out('teachers'))['allowed']and
             not all(path(k,n).is_file()for k in TRAIN)):
            assert not Path('sealed').exists()
            run('sample',n)
        use=read(out('teachers'))['allowed']
        if not use:break
        jobs=[]
        for k in TRAIN:
            src=label(k,n-1);dest=label(k,n)
            assert ready(src)
            if not ready(dest):
                jobs.append(dict(src=weights(src),dst=weights(dest),data=str(path(k,n)),mode='plain'))
        if jobs:
            assert not Path('sealed').exists()
            save('request.json',dict(jobs=jobs))
            run('learn',n)
        assert all(ready(label(k,n))for k in TRAIN)
        log('round done',n)
    if use:assert all(ready(k)for k in roster)
    if not Path('sealed').exists():save('sealed',dict(at=time.time(),models=list(roster)if use else []))
    if use and not all(out(j+k).is_file()for j in ('new','old')for k in roster):run('sample','check')
    z=collect()
    save(out('report'),z)
    log('complete',z['gate'])

if __name__=='__main__':main()
