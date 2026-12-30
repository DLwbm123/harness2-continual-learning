"""Replication runner. The source module is supplied privately; public outputs are scalar summaries only."""
from pathlib import Path
import os,sys,subprocess,json,time,signal
def save(p,x):
    t=p.with_suffix('.pending')
    t.write_text(json.dumps(x,allow_nan=False))
    t.replace(p)
def worker(text,out):
    import numpy as np
    scope={'__name__':'provided'}
    exec(compile(text,'input.py','exec'),scope)
    for line in sys.stdin:
        item=json.loads(line)
        job,stem=item['job'],item['name']
        t=time.monotonic()
        ret=scope['run'](tuple(job))
        save(out/(stem+'.json'),dict(job=job,metrics=ret,seconds=time.monotonic()-t))
def main(source,root,items,limit=10800):
    root.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    assert sum(p.stat().st_size for p in root.glob('*.json'))<20_000_000
    pending=[v for v in items if not (root/(v['name']+'.json')).is_file()]
    if not pending:return
    pending=sorted(pending,key=lambda x:(x['job'][1],x['job'][0],x['job'][3]))
    children=[]
    basis='from pathlib import Path\nimport sys,os,json,time,signal\nsignal.alarm('+str(limit)+')\n'
    basis+=Path(__file__).read_text().split('def main(')[0]
    # The input is code-reviewed and supplies numerical functions only.
    try:
        for _ in range(min(2,len(pending))):
            # Give each interpreter its own job list, avoiding interactive evaluation.
            args=[sys.executable,'-B','-u','-']
            child=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL)
            jobs=pending[len(children)::2]
            body=basis+'\nimport io\nsys.stdin=io.StringIO('+repr(''.join(json.dumps(j)+'\n' for j in jobs))+')\nworker('+repr(source)+',Path('+repr(str(root))+'))'
            children.append(child)
            child.stdin.write(body.encode());child.stdin.close()
        subprocess.run(['ps','-p',','.join(map(str,[os.getpid()]+[p.pid for p in children])),'-o','pid,ppid,nice,args'])
        print('pending',len(pending),flush=True)
        left=len(items)-len(pending)
        while any(c.poll() is None for c in children):
            if time.monotonic()-start>limit:raise TimeoutError()
            n=len(list(root.glob('*.json')))
            if n>left and (n>=left+10 or not left):
                print('done',n,'elapsed',round(time.monotonic()-start,1),flush=True);left=n
            time.sleep(3)
        assert all(c.wait()==0 for c in children)
        assert all((root/(i['name']+'.json')).is_file() for i in items)
        print('complete',len(items),round(time.monotonic()-start,1),flush=True)
    finally:
        for c in children:
            if c.poll() is None:c.terminate()
def grid():
    return [dict(name=f'{int(sparse)}_{k}_{seed}',job=[k,seed,300,sparse,.003,.3])
            for seed in range(200,220) for k in ('plain','kl','gpi_kl','kl_base','full') for sparse in (True,False)]
