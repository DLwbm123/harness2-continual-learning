"""Run one learner or one rollout engine at any time, using the existing wall and storage guard."""
from io328 import *
import subprocess
from measure import ARMS,TRAIN,collect,training_data

gpu=os.environ['CUDA_VISIBLE_DEVICES']
assert gpu in list('01234567')
os.environ.update(VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
    VLLM_USE_V1='1',VLLM_HOST_IP='127.0.0.1',VLLM_PORT=str(45040+int(gpu)),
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
    if file=='online':os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    subprocess.run(['./runenv/bin/python','-Bu',file+'.py'],check=True)

def ready(tag):
    return all((Path(weights(tag))/u).is_file()for u in ('stats.json','state.pt','adapter_model.safetensors'))

def main():
    for j in range(1,5):
        if not all(training_data(k,j).exists()for k in TRAIN):
            assert not Path('sealed').exists()
            run('sample',j)
        jobs=[]
        for k,mode in TRAIN.items():
            src='Y'if j==1 else k+str(j-1)
            assert ready(src)
            dest=k+str(j)
            if not ready(dest):
                jobs.append(dict(src=weights(src),dst=weights(dest),data=str(training_data(k,j)),mode=mode,seed=35113+j))
        if jobs:
            assert not Path('sealed').exists()
            save('request.json',dict(jobs=jobs))
            run('online',j)
        assert all(ready(k+str(j))for k in TRAIN)
        log('cycle',j)
    assert all(ready(k)for k in ARMS)
    if not Path('sealed').is_file():save('sealed',dict(at=time.time(),models=list(ARMS)))
    if not all(out(k+tag).is_file()for k in ('new','old') for tag in ARMS):run('sample','check')
    z=collect()
    save(out('report'),z)
    log('complete',z['gate'])

if __name__=='__main__':main()

