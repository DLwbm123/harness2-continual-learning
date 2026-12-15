"""Bounded local checkpoint preparation. No downloaded code is executed."""
import concurrent.futures as cf
import json,os,shutil,subprocess,urllib.request as req,time
from pathlib import Path
d=Path(__file__).parent
dest=d/'base'
dest.mkdir(exist_ok=True)
url='https://www.modelscope.cn/api/v1/models/Qwen/Qwen3-4B-Instruct-2507/repo/files?Revision=master&Recursive=true'
base='https://modelscope.cn/models/Qwen/Qwen3-4B-Instruct-2507/resolve/master/'
deadline=int(Path('trial245/deadline').read_text())-60
anchor=int(Path('trial245/baseline').read_text())
def size():
    return int(subprocess.check_output(['du','-s','-B1','.']).split()[0])
def check():
    assert time.time()<deadline and shutil.disk_usage('.').free>250_000_000_000
    assert size()-anchor<11_500_000_000
check()
index=json.load(req.urlopen(url,timeout=25))['Data']['Files']
files={s['Path']:s['Size'] for s in index if s['Path'].endswith(('.safetensors','.json','.txt')) and s['Path']!='configuration.json'}
assert len(files)==10 and all(k==Path(k).name for k in files)
assert 8_000_000_000 < sum(files.values()) <8_200_000_000
new=sum(n-((dest/k).stat().st_size if (dest/k).exists() else 0) for k,n in files.items())
assert size()-anchor+new<10_800_000_000
plan=dict(files=files,revision={f['Path']:f['Revision'] for f in index if f['Path'] in files},anchor=anchor,start=size(),deadline=deadline)
(d/'plan.json').write_text(json.dumps(plan,indent=2))
print('plan',sum(files.values()),plan['start'])
def fetch(k):
    p=dest/k
    for i in range(9):
        off=p.stat().st_size if p.exists() else 0
        if off==files[k]:return
        assert 0<=off<files[k]
        check()
        try:
            link=base+k
            if i%2:link=link.replace('https://modelscope.cn','https://www.modelscope.cn')
            h={'Range':'bytes=%d-'%off} if off else {}
            with req.urlopen(req.Request(link,headers=h),timeout=60) as r:
                if off and (r.status!=206 or not r.getheader('Content-Range','').startswith('bytes %d-'%off)):
                    raise IOError('range')
                with p.open('ab') as f:
                    last=time.monotonic()
                    while off<files[k]:
                        s=r.read(min(2**20,files[k]-off))
                        if not s:break
                        f.write(s)
                        off+=len(s)
                        if time.monotonic()-last>=15:
                            check()
                            print('progress',k,off)
                            last=time.monotonic()
                if off==files[k]:
                    print('complete',k,off)
                    return
        except Exception as e:
            print('retry',k,off,type(e).__name__,getattr(e,'code',0))
        time.sleep(min(20,2+2*i))
    raise RuntimeError(k)
with cf.ThreadPoolExecutor(3) as pool:list(pool.map(fetch,sorted(files,key=files.get,reverse=True)))
check()
assert all((dest/k).stat().st_size==n for k,n in files.items())
assert set(json.loads((dest/'model.safetensors.index.json').read_text())['weight_map'].values())=={k for k in files if k.endswith('safetensors')}
print('READY',size()-anchor)
(d/'ready').write_text(str(int(time.time())))
