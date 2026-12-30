"""Recompute the paired development result."""
from pathlib import Path
import json
from collections import Counter
def analyze(arms):
    keys=['see1','take1','first','see2','take2','both','same','invalid']
    stats={k:{key:sum(x[key] for x in v['rows']) for key in keys} for k,v in arms.items()}
    result={}
    for k in 'URP':
        plus=minus=0
        d=Counter()
        for a,b in zip(arms['J']['rows'],arms[k]['rows'],strict=True):
            assert (a['q'],a['rep'])==(b['q'],b['rep'])
            diff=a['same']-b['same']
            d[str(a['q'])]+=diff
            plus+=diff>0
            minus+=diff<0
        n=sum((x>0)-(x<0) for x in d.values())
        result[k]=dict(win=plus,loss=minus,parents=n,by=d,
                       passed=plus-minus>=2 and n>=2 and stats['J']['first']>=stats[k]['first'])
    return dict(counts=stats,pairs=result,passed=all(v['passed'] for v in result.values()))
def audit(r):
    print(r['fit'],r['resources'])
    assert analyze(r['arms'])==r['summary']
    print(r['summary'])
    for k,v in r['arms'].items():
        print(k,v['planner'],v['solver'],*[dict(sum((Counter(x[n]) for x in v['rows']),Counter())) for n in ('hints','followed')])
if __name__=='__main__':audit(json.loads(Path('recorded/summary.json').read_text()))
