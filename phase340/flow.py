"""Freeze all four instructions before generating any continuations."""
from io328 import *
from collections import Counter
from analyze import analyze
from audit import audit
import subprocess
os.environ.update(VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
    VLLM_USE_V1='1',VLLM_HOST_IP='127.0.0.1',VLLM_PORT=str(44920+int(os.environ['CUDA_VISIBLE_DEVICES'])),
    VLLM_CACHE_ROOT=str(Path('cache/engine').resolve()),VLLM_CONFIG_ROOT=str(Path('cache/cfg').resolve()))

def main():
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu in list('01234567')
    if not Path('sealed').exists():save('sealed',dict(at=time.time(),nets=['r3','base'],cues='NTCG'))
    paths={(net,cue,j):out(net+cue+str(j)) for net in ('r3','base') for cue in 'NTCG' for j in range(0,80,8)}
    if any(not p.is_file() for p in paths.values()):
        while True:
            free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
                     '--format=csv,noheader,nounits'],text=True))
            if free>=30000:break
            log('waiting',free)
            time.sleep(69)
        log('launch',free)
        subprocess.run(['./runenv/bin/python','-Bu','sample.py'],check=True)
    data={k:read(v) for k,v in paths.items()}
    rows=[x for batch in data.values() for x in batch['rows']]
    for x in rows:
        assert x['toward']<=x['valid'] and x['missing']+x['outside']==1-x['valid']
        assert x['correctable']==(1-x['valid'])*x['menu'] and x['fixed']==x['toward']+x['correctable']
    lengths=Counter(str(x-y) for j in range(0,80,8) for x,y in zip(
        data['r3','G',j]['lens'],data['r3','C',j]['lens'],strict=True))
    result=analyze(rows)
    costs=[sum(v['cost'][i] for v in data.values()) for i in range(2)]
    save(out('report'),dict(rows=rows,summary=result,length_deltas=lengths,natural_cost=costs,menu_calls=640,previous=audit()))
    log('complete',len(rows),costs,result['criteria'])

if __name__=='__main__':main()
