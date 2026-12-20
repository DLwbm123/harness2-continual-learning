"""Fetch the public safetensors shards into the new directory. No credentials."""
import sys, time, os, shutil, json, urllib.request, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
D=ROOT/'assets'
D.mkdir(exist_ok=True)
size=[4900037024,4915959512,4983067656,335570376]
ref='1d8ad4ca9b3dd8059ad90a75d4983776a23d44af'
base='https://hf-mirror.com/Qwen/Qwen3-Embedding-8B/resolve/'+ref+'/'
deadline=int((ROOT/'origin').read_text())+7200
assert ROOT.stat().st_dev==Path('/data').stat().st_dev and sum(size)<16_000_000_000
lock=threading.Lock()
def chunk(x):
    i,start,end=x
    path=D/f'model-{i+1:05d}-of-00004.safetensors'
    key=f'{i}/{start}'
    if key in done: return
    off=start
    for t in range(5):
        if time.time()>=deadline or shutil.disk_usage(D).free<270_000_000_000:
            raise RuntimeError('budget')
        try:
            req=urllib.request.Request(base+path.name,headers={'Range':f'bytes={off}-{end-1}','Accept-Encoding':'identity'})
            with urllib.request.urlopen(req,timeout=65) as r,path.open('r+b') as dest:
                expected=f'bytes {off}-{end-1}/{size[i]}'
                if r.status!=206 or r.headers.get('Content-Range')!=expected:
                    raise ValueError('unexpected range '+str(r.headers.get('Content-Range')))
                dest.seek(off)
                while off<end:
                    b=r.read(min(end-off,2**20))
                    if not b: raise IOError('short read')
                    dest.write(b)
                    off+=len(b)
            with lock:
                with (ROOT/'parts').open('a') as f: print(key,file=f)
                done.add(key)
                if len(done)%8==0: print(len(done),len(jobs),int(time.time()),flush=True)
            return
        except Exception as e:
            print('retry',key,t,type(e).__name__,getattr(e,'code',''),str(e)[:65] if isinstance(e,ValueError) else '',flush=True)
            time.sleep(2+t)
    raise RuntimeError('failed range '+key)

done=set((ROOT/'parts').read_text().splitlines()) if (ROOT/'parts').exists() else set()
jobs=[]
for i,n in enumerate(size):
    p=D/f'model-{i+1:05d}-of-00004.safetensors'
    if not p.exists():
        assert not any(key.startswith(str(i)+'/') for key in done)
        p.touch(exist_ok=False)
    assert p.stat().st_size<=n
    for start in range(0,n,64*2**20):
        jobs.append((i,start,min(n,start+64*2**20)))
with ThreadPoolExecutor(6) as pool:
    for _ in pool.map(chunk,jobs): pass
assert len(done)==len(jobs)
for i,n in enumerate(size):
    assert (D/f'model-{i+1:05d}-of-00004.safetensors').stat().st_size==n
(ROOT/'ready').write_text(str(int(time.time())))
print('complete',int(time.time()),flush=True)
