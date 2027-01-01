"""One CPU, prior training inputs only. Reproduce public returns after changing trajectory order."""
from pathlib import Path
import json,time
from world import Pool
def check():
    ids=json.loads(Path('train.json').read_text())
    seq=json.loads(Path('../trial355/output/train1.json').read_text())
    assert len(ids)==9
    rows={q:sorted([x for x in seq if x['q']==q],key=lambda e:e['rep'])for q in range(9)}
    pool=Pool()
    durations=[];steps=0
    try:
        for n in range(3):
            work=[rows[q][(j+n)%2]for q in range(9)for j in range(2)]
            if n==1:work.reverse()
            t=time.monotonic()
            states=pool.batch(dict(op='start',ids=[ids[x['q']]for x in work],audit=False))
            elapsed=time.monotonic()-t
            durations.append(round(elapsed,3))
            assert len(states)==18 and len(pool.idle)==18
            for i in range(max(len(e['steps'])for e in work)):
                actions=[]
                for j,ep in enumerate(work):
                    if i>=len(ep['steps']):actions.append(None);continue
                    row=ep['steps'][i]
                    assert row['menu']==states[j][1]and row['act']in states[j][1]
                    actions.append(row['act'])
                results=pool.batch(dict(op='step',actions=actions,audit=False))
                for j,s in enumerate(results):
                    if actions[j]is None:assert s is None;continue
                    assert s[1]is None
                    row=work[j]['steps'][i]
                    states[j]=s[0];steps+=1
                    if states[j]is None:assert not row['after']and i+1==len(work[j]['steps'])
                    else:assert states[j]==[row['obs'],row['after']]
            print('episode groups',n+1,'verified actions',steps,'start seconds',durations,flush=True)
    finally:pool.close()
if __name__=='__main__':check()
