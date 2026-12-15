"""Download the same SGD revision as the training cache, via an explicit proxy only."""
from pathlib import Path
import concurrent.futures
import gzip
import os
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RUN=ROOT/'runs'/HERE.name
sys.path.insert(0,str(ROOT/'phase71'))
from source import REVISION, BASE


def fetch(part,name):
    assert part in ('dev','test') and '/' not in name
    dst=RUN/part/(name+'.json.gz')
    if dst.exists():
        return dst.stat().st_size
    proxy=os.environ.get('HTTPS_PROXY','')
    if not proxy or os.environ.get('NO_PROXY','') or os.environ.get('no_proxy',''):
        raise RuntimeError('Use an explicit proxy for all GitHub traffic')
    url=BASE+REVISION+'/'+part+'/'+name+'.json'
    args=['curl','-qfsSL','--proto','=https','--proto-redir','=https','--proxy',proxy,
          '--max-time','45','--retry','2','--config','-']
    data=subprocess.run(args, input=('url = "'+url+'"\n').encode(), stdout=subprocess.PIPE,
                        check=True,timeout=155).stdout
    assert data.lstrip().startswith(b'[') and data.rstrip().endswith(b']')
    tmp=dst.with_suffix('.part')
    with gzip.open(tmp,'wb',compresslevel=3) as f:
        f.write(data)
    tmp.replace(dst)
    return dst.stat().st_size


def get():
    start=float((RUN/'begin').read_text())
    assert time.time()+400<start+82800
    for part,n in [('dev',20),('test',34)]:
        (RUN/part).mkdir(exist_ok=True)
        names=['schema']+[f'dialogues_{i:03d}' for i in range(1,n+1)]
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            result=list(pool.map(lambda name:fetch(part,name),names))
        print(part, len(result),sum(result),flush=True)


if __name__=='__main__':
    get()
