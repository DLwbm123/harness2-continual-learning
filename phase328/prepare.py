"""Fetch public data-only model artifacts into the bounded run directory."""
import concurrent.futures,json,os,time,shutil,urllib.request as u
from pathlib import Path
def log(*msg):print(time.strftime('%FT%T'),*msg,flush=True)
def protect():
    assert time.time()<int(Path('deadline').read_text())-300
    assert shutil.disk_usage('.').free>250_000_000_000
    assert sum(x.stat().st_blocks*512 for q in ('model','index') for x in Path(q).glob('*')) < 12_000_000_000
def fetch(job):
    d,name,k,n=job
    path=Path(d,k)
    for attempt in range(8):
        protect()
        off=path.stat().st_size if path.exists() else 0
        if off==n:return
        assert 0<=off<n
        prefix='www.' if attempt%2 else ''
        url=f'https://{prefix}modelscope.cn/models/Qwen/{name}/resolve/master/{k}'
        try:
            with u.urlopen(u.Request(url,headers={'Range':f'bytes={off}-'} if off else {}),timeout=60) as r:
                if off and (r.status!=206 or not r.getheader('Content-Range','').startswith(f'bytes {off}-')):raise ValueError('bad range')
                with path.open('ab') as out:
                    while off<n:
                        data=r.read(min(2**20,n-off))
                        if not data:break
                        out.write(data)
                        off+=len(data)
                        if off%(128*2**20)<2**20:protect();log(d,k,off,n)
            if off==n:log('ok',d,k,n);return
        except Exception as e:log('retry',d,k,attempt,type(e).__name__,getattr(e,'code',None))
        time.sleep(min(20,2**attempt))
    raise RuntimeError(k)
jobs=[]
sizes={}
for d,name in [('model','Qwen3-4B'),('index','Qwen3-Embedding-0.6B')]:
    Path(d).mkdir(exist_ok=True)
    url=f'https://www.modelscope.cn/api/v1/models/Qwen/{name}/repo/files?Revision=master&Recursive=true'
    rows=json.load(u.urlopen(url,timeout=20))['Data']['Files']
    for row in rows:
        k=row['Path']
        if Path(k).name!=k or k not in ('config.json','tokenizer_config.json','tokenizer.json','vocab.json','merges.txt','generation_config.json','model.safetensors.index.json') and not k.endswith('.safetensors'):continue
        jobs.append((d,name,k,row['Size']))
        sizes[d+'/'+k]=[row.get('Revision'),row['Size']]
assert 9_000_000_000<sum(j[-1] for j in jobs)<9_500_000_000
Path('artifacts.json').write_text(json.dumps(sizes))
log('bytes',sum(j[-1] for j in jobs))
with concurrent.futures.ThreadPoolExecutor(3) as ex:list(ex.map(fetch,jobs))
protect()
assert all((Path(d,k)).stat().st_size==n for d,_,k,n in jobs)
Path('prepared').touch()
log('ready')
