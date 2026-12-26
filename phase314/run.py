"""Private launch ledger and two ordered, non-overlapping child processes per stage."""
import os
from pathlib import Path
import subprocess
import time
from common import BUDGET,ORDERS,OUT,load,save,stamp,tag
from admit import wait_for_room

def environment(slot):
    assert slot in ORDERS and os.environ['CUDA_VISIBLE_DEVICES']==slot
    os.environ.update(VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
                      VLLM_USE_V1='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_HOST_IP='127.0.0.1',
                      VLLM_PORT=str(43390+int(slot)),TOKENIZERS_PARALLELISM='false')
    for k,folder in [('VLLM_CACHE_ROOT','engine'),('VLLM_CONFIG_ROOT','cfg'),('TORCHINDUCTOR_CACHE_DIR','compiler'),
                     ('TRITON_CACHE_DIR','kernels'),('CUDA_CACHE_PATH','bin')]:
        path=Path('cache',slot,folder).resolve()
        path.mkdir(parents=True,exist_ok=True)
        os.environ[k]=str(path)

def inspect_group(slot):
    rows=subprocess.check_output(['ps','-ww','-g',str(os.getpgrp()),'-o','pid=,pgid=,args='],text=True)
    table={int(r.split(None,1)[0]):r.strip() for r in rows.splitlines() if r.strip()}
    lines=subprocess.check_output(['nvidia-smi','-i',slot,'--query-compute-apps=pid,process_name,used_memory',
                                    '--format=csv,noheader,nounits'],text=True)
    mine=[]
    for line in lines.splitlines():
        if not line.strip():continue
        pid,name,mb=line.strip().rsplit(',',2)
        if pid.strip().isdigit() and int(pid) in table:mine.append((int(pid),name.strip(),int(mb)))
    return [s for s in table.values() if 'ps -ww -g' not in s],mine

def launch(slot,name,key):
    done=OUT/(key+'.ok')
    if done.exists():return
    wait_for_room(BUDGET)
    procs,gpu=inspect_group(slot)
    if gpu:raise RuntimeError('previous worker still present')
    stamp('start',key,name)
    start=time.time()
    peak=0
    previous=None
    p=subprocess.Popen(['./runenv/bin/python','-B','-u',name])
    try:
        while True:
            procs,gpu=inspect_group(slot)
            signature=(procs,[x[:2] for x in gpu])
            peak=max(peak,sum(x[2] for x in gpu))
            if signature!=previous:
                with Path('names'+slot+'.log').open('a') as f:
                    print(time.time(),key,*procs,gpu,file=f,sep='\n')
                previous=signature
            try:
                result=p.wait(timeout=4 if time.time()-start<40 else 12)
                break
            except subprocess.TimeoutExpired:pass
    finally:
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=15)
            except subprocess.TimeoutExpired:p.kill();p.wait()
    if result:raise RuntimeError(f'child stopped with status {result}')
    for _ in range(10):
        if not inspect_group(slot)[1]:break
        time.sleep(1.)
    else:raise RuntimeError('device still in use by previous process')
    save(done,dict(elapsed=time.time()-start,sampled_peak_mib=peak))
    stamp('finished',key,'peak MiB',peak)

def enroll(slot):
    mine=OUT/(slot+'.trained')
    if not mine.exists():save(mine,dict(at=time.time()))
    cutoff=int(Path('deadline').read_text())
    paths=[OUT/(s+'.trained') for s in ORDERS]
    while not all(x.exists() for x in paths):
        if time.time()>=cutoff-2700:return False
        time.sleep(5.)
    return max(load(p)['at'] for p in paths)<=cutoff-2700

def main():
    slot=os.environ['SLOT']
    environment(slot)
    for j in range(2):
        os.environ['LEVEL']=str(j)
        key=tag(slot,j)
        launch(slot,'sample.py',key+'.sample')
        launch(slot,'update.py',key+'.update')
    if enroll(slot):launch(slot,'check.py',slot+'.score')
    else:stamp('terminal evaluation time unavailable')
    save(OUT/(slot+'.done'),dict(at=time.time()))
    stamp('complete')

if __name__=='__main__':main()
