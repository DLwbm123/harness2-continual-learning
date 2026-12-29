"""Resume slow downloads with bounded, ordered range requests."""
from pathlib import Path
import time,json,concurrent.futures,shutil,urllib.request as u
def check():
    assert time.time()<int(Path('deadline').read_text())-180 and shutil.disk_usage('.').free>250_000_000_000
def chunk(pair):
    a,b=pair
    for i in range(8):
        check()
        try:
            h='www.modelscope.cn' if i%2==0 else 'modelscope.cn'
            url=f'https://{h}/models/Qwen/Qwen3-4B/resolve/master/{f.name}'
            with u.urlopen(u.Request(url,headers={'Range':f'bytes={a}-{b-1}'}),timeout=20) as r:
                assert r.status==206 and r.getheader('Content-Range')==f'bytes {a}-{b-1}/{n}'
                z=r.read(b-a)
                if len(z)==b-a:return z
        except Exception as e:print('retry',i,a,type(e).__name__,flush=True)
        time.sleep(1+i)
    raise RuntimeError('incomplete')
art=json.load(open('artifacts.json'))
assert sum(x[1] for x in art.values())<9_500_000_000
for name,(_,n) in art.items():
    f=Path(name)
    start=f.stat().st_size
    if start==n:continue
    assert start<n and name.startswith('model/model-') and f.suffix=='.safetensors'
    step=32*1024*1024
    seq=[(i,min(n,i+step)) for i in range(start,n,step)]
    with f.open('ab') as stream, concurrent.futures.ThreadPoolExecutor(4) as pool:
        for j in range(0,len(seq),6):
            for v in pool.map(chunk,seq[j:j+6]):check();stream.write(v)
            print(time.strftime('%T'),f.name,stream.tell(),n,flush=True)
    assert f.stat().st_size==n
Path('prepared').touch()
print('ready',flush=True)
