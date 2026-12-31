"""Run one learner or one rollout engine at any time, using the existing wall and storage guard."""
from io328 import *
import subprocess
from measure import ARMS,collect,common

gpu=os.environ['CUDA_VISIBLE_DEVICES']
assert gpu in list('01234567')
os.environ.update(VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
    VLLM_USE_V1='1',VLLM_HOST_IP='127.0.0.1',VLLM_PORT=str(45030+int(gpu)),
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
    if file=='update':os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    subprocess.run(['./runenv/bin/python','-Bu',file+'.py'],check=True)

def main():
    if not out('comparisons').is_file():run('sample','prepare')
    if not read(out('chosen'))['ready']:
        save(out('report'),dict(stage='not_enough',**common()))
        log('insufficient evidence')
        return
    def ready(tag):return all((Path(weights(tag))/u).is_file() for u in ('stats.json','state.pt','adapter_model.safetensors'))
    if not all(ready(k)for k in ARMS):run('update','fit')
    assert all(ready(k)for k in ARMS)
    if not Path('sealed').is_file():save('sealed',dict(at=time.time(),models=list(ARMS)))
    if not all(out(k+tag).is_file()for k in ('new','old') for tag in ARMS):run('sample','check')
    z=collect()
    save(out('report'),z)
    log('complete',z['gate'])

if __name__=='__main__':main()
