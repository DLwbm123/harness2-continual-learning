"""Probe before opening any native outcomes. One actor or one CPU replay worker."""
from io328 import *
from analyze import analyze
import subprocess
os.environ.update(VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
    VLLM_USE_V1='1',VLLM_HOST_IP='127.0.0.1',VLLM_PORT=str(44900+int(os.environ['CUDA_VISIBLE_DEVICES'])),
    VLLM_CACHE_ROOT=str(Path('cache/engine').resolve()),VLLM_CONFIG_ROOT=str(Path('cache/cfg').resolve()))

def main():
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu in list('01234567')
    if not Path('sealed').exists():
        save('sealed',dict(at=time.time(),nets=['base','a','r3','n4'],cues=['N','Q']))
    if not Path('evaluated').exists():
        while True:
            free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free',
                     '--format=csv,noheader,nounits'],text=True))
            if free>=30000:break
            log('waiting',free)
            time.sleep(65)
        log('launch',free)
        subprocess.run(['./runenv/bin/python','-Bu','sample.py'],check=True)
    if not out('score').exists():subprocess.run(['./simenv/bin/python','-Bu','score.py'],check=True)
    rows=read(out('score'))
    result=analyze(rows)
    cost=[sum(read(k)['cost'][j] for k in read('evaluated')['packs']) for j in range(2)]
    save(out('report'),dict(rows=rows,summary=result,decoded=cost))
    log('complete',len(rows),cost,result['criteria'])

if __name__=='__main__':main()
