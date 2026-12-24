"""Conditional diagnostic on fixed recorded training returns. No replay or task labels."""
from pathlib import Path
from math import sqrt,isclose
import json

def advantage(x):
    avg=sum(x)/4
    sd=sqrt(sum((z-avg)**2 for z in x)/4)
    return [(z-avg)/sd for z in x] if sd>1e-5 else [0.]*4

def compare(scores,limit):
    reduced=[min(value,limit) for value in scores]
    actual,cap=advantage(scores),advantage(reduced)
    return dict(credit_changed=int(any(a>b+1e-5 for a,b in zip(scores,reduced))),
                normalized_changed=int(any(not isclose(a,b,abs_tol=1e-5) for a,b in zip(actual,cap))),
                activated=int(any(actual) and not any(cap)),
                inactive=int(not any(actual)),active=int(any(actual)))

def diagnostic():
    assert Path('guard.exit').read_text().strip()=='0'
    result={}
    for a in 'ASRH':
        assert Path('output',a+'.done').exists()
        batches=[json.loads(row) for row in Path('output',a+'.jsonl').read_text().splitlines()]
        completed={(r['stage'],r['batch']):r for r in batches}
        per_family=[]
        for f in range(4):
            scores=[]
            for t in (f,f+6):
                for b in range(3):
                    item=completed[t,b]
                    r=item['returns']
                    assert len(r)==16 and item['placements']==sum(x>.999 for x in r)
                    scores.extend([compare(r[i:i+4],.5 if f==0 else 2/3) for i in range(0,16,4)])
            assert len(scores)==24
            per_family.append({k:sum(x[k] for x in scores) for k in scores[0]})
        result[a]=dict(groups=96,per_family=per_family,
                       totals={k:sum(f[k] for f in per_family) for k in per_family[0]})
    return result

if __name__=='__main__':print(json.dumps(diagnostic(),indent=2))
