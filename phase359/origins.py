"""Compare what the two teachers actually provided, separate from final student performance."""
from itertools import product
from pathlib import Path
from collections import Counter
import json

def swap(net):
    # Exploratory two-sided paired sign randomization, one sign per parent or room.
    nonzero=[abs(x)for x in net if x]
    extreme=sum(abs(sum(a*b for a,b in zip(nonzero,signs)))>=abs(sum(net))
                for signs in product((-1,1),repeat=len(nonzero)))
    return extreme/2**len(nonzero)

def audit(z):
    teachers=z['teachers']
    common=teachers['same']
    assert len(common)==9
    x,y=[teachers[k] for k in ('P','B')]
    records=[{(v['q'],v['rep']):v for v in rows['data']}for rows in (x,y)]
    assert records[0].keys()==records[1].keys() and len(records[0])==72
    reached=[]
    for j in (1,2,3):
        paired=Counter()
        net=[0]*9
        for key,seq in records[0].items():
            q,r=key
            a=int(seq['cuts'][j]>0)
            b=int(records[1][key]['cuts'][j]>0)
            paired[a,b]+=1
            net[q]+=a-b
        access=Counter()
        for q,(left,right)in enumerate(zip(x['choice'],y['choice'],strict=True)):
            assert q==left['q']==right['q']
            u,v=left['cuts'][j],right['cuts'][j]
            if u and v:mode='same'if u==v and u<=common[q]else'different'
            else:mode='P'if u else'B'if v else'neither'
            access[mode]+=1
        item=dict(level=j,matched=[paired[p]for p in ((1,1),(1,0),(0,1),(0,0))],
                  selected=[access[k]for k in ('same','different','P','B','neither')],
                  parent_delta=net)
        assert sum(item['matched'])==72 and sum(item['selected'])==9
        reached.append(item)
    if not teachers['allowed']:return dict(reached=reached)
    by=[Counter()for q in range(9)]
    for left,right in zip(z['groups']['P'],z['groups']['B'],strict=True):
        for a,b in zip(left,right,strict=True):
            q=a['q'];assert q==b['q']
            if not a['t'] and not b['t']:mode='open'
            elif a['stage']!=b['stage']:mode='level'
            elif a['t']==b['t'] and a['t']<=common[q]:mode='same'
            else:mode='route'
            by[q][mode]+=1
    counts=sum(by,Counter())
    assert sum(counts.values())==108
    changed=[c['level']+c['route']for c in by]
    sensitivity={}
    for k in ('R','G4','B','S'):
        comp=z['paired']['E']['P_'+k]
        sensitivity[k]=[swap(comp[name]['net']) for name in ('q','layouts')]
    return dict(reached=reached,starts=[counts[k]for k in ('open','same','route','level')],
                changed=changed,sensitivity=sensitivity)

if __name__=='__main__':
    z=json.loads((Path(__file__).parent/'recorded/summary.json').read_text())
    print(audit(z))
