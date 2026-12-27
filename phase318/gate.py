"""Fixed-history, stage-lagged decision audit. Only anonymous scene sums are needed."""
from collections import Counter
from statistics import mean
from pathlib import Path
import json

def rates(rows):
    rows=[x for x in rows if x.get('n')]
    if not rows:return None
    return dict(scenes=len(rows),total=dict(sum((Counter(x) for x in rows),Counter())),
                pct={k:round(100*mean(x[k]/x['n'] for x in rows),4)
                     for k in ('U','K','U_word','K_word','U_both','K_both')})

def history(rows):
    return [(r['plus']-r['minus'])/r['distinct'] for r in rows if r.get('distinct')]

def evaluate(scene,previous):
    kinds=['empty','held']
    pooled=history([sum((Counter(y) for y in s.values()),Counter()) for s in previous])
    base=mean(pooled) if pooled else 0.
    local={}
    for kind in kinds:
        support=history([s[kind] for s in previous])
        value=(sum(support)+base)/(len(support)+1)
        local[kind]=dict(support=len(support),estimate=value,accept=bool(support and value>0.))
    scores=Counter(n=0,U=0,K=0,pooled=0,context=0,selected=0,added=0,lost=0)
    for kind,r in scene.items():
        if not r:continue
        take=local[kind]['accept']
        scores.update(n=r['n'],U=r['U'],K=r['K'],pooled=r['K'] if base>0 else r['U'],
                      context=r['K'] if take else r['U'],selected=r['distinct'] if take else 0,
                      added=r['plus'] if take else 0,lost=r['minus'] if take else 0)
    return dict(pooled_prior=base,conditions=local,scores=dict(scores))

def audit(data,original):
    assert len(data)==10
    for scene,check in zip(data,original['scenes'],strict=True):
        sums=sum((Counter(x) for x in scene.values()),Counter())
        assert sums['n']==check['n'] and sums['distinct']==check['opportunity']['K-U']['distinct']
        for option in ['U','K']:
            assert sums[option]==check['opportunity'][option]
            assert sums[option+'_word']==check['goal'][option]
    stages=[evaluate(data[i],data[:i//2*2]) for i in range(2,10)]
    rows=[s['scores'] for s in stages if s['scores']['n']]
    out={k:rates([s[k] for s in data]) for k in ['empty','held']}
    out['later_rates']={k:round(100*mean(r[k]/r['n'] for r in rows),4) for k in ('U','K','pooled','context')}
    out['later_counts']={k:sum(r[k] for r in rows) for k in rows[0]}
    out['stages']=stages
    return out

if __name__=='__main__':
    folder=Path(__file__).resolve().parent/'recorded'
    read=lambda n:json.loads((folder/n).read_text())
    result=audit(read('strata.json'),read('summary.json'))
    (folder/'gate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['later_rates'])
