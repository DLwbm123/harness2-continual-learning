"""After-the-fact diagnostic on the Phase 328 training-side selection panel only.
Never import from the launch, rollout or selection path.
"""
from pathlib import Path
import json
def diagonals(base):
    from collections import Counter
    from statistics import mean
    groups={}
    def load(k):return json.loads((base/(k+'.json')).read_text())
    for j in range(2):
        for when in ['pre','post']:
            key=when+str(j)
            x=sorted((v for v in load(key) if v['f']==2),key=lambda v:v['q'])
            assert [v['q'] for v in x]==[0,1]
            groups[key]=[dict(q=e['q'],v=e['reward'],fallback=e['fallback'],n=e['n']) for e in x]
    def avg(k):return mean(v['v'] for v in groups[k])
    effect={when:avg(when+'1')-avg(when+'0') for when in ['pre','post']}
    effect['diff']=effect['post']-effect['pre']
    train=[]
    for k in ['x2','y2']:
        x=load(k)
        assert len(x)==16 and all(e['f']==2 for e in x)
        vals=[[e['reward'] for e in x if e['q']==q] for q in range(4)]
        train.append(dict(mean=mean(e['reward'] for e in x),active=sum(len(set(y))>1 for y in vals),
                       full=sum(e['reward']==1 for e in x),fallback=sum(e['fallback'] for e in x),by_q=list(map(mean,vals))))
    return dict(panel=groups,effect=effect,training=train)
if __name__=='__main__':
    print(json.dumps(diagonals(Path('../trial328/output'))))
