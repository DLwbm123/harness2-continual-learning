"""Anonymous paired analysis."""
from pathlib import Path
from collections import Counter
import json

def compare(groups,full):
    fields=('first','both','same','invalid') if full else ('direct','ok','exact','invalid')
    scores={k:{f:sum(x[f] for x in v['rows']) for f in fields} for k,v in groups.items()}
    pair={}
    key='same' if full else 'ok'
    for k in 'NU':
        by=Counter()
        plus=minus=0
        for x,y in zip(groups['L']['rows'],groups[k]['rows'],strict=True):
            assert all(x[j]==y[j] for j in ('q','rep','idx'))
            delta=int(x[key])-int(y[key])
            by[x['q']]+=delta
            plus+=delta>0
            minus+=delta<0
        passed=sum((v>0)-(v<0) for v in by.values())
        gate=plus-minus>=(2 if full else 4) and passed>=2
        if full:gate=gate and scores['L']['first']>=scores[k]['first']
        pair[k]=dict(win=plus,loss=minus,net=plus-minus,by=dict(by),parents=passed,passed=gate)
    return dict(counts=scores,pairs=pair,passed=all(v['passed'] for v in pair.values()))

def audit(r):
    print('fit',r['fit'])
    for key,full in (('dev',False),('full',True)):
        if key not in r:continue
        h=compare(r[key],full)
        assert json.loads(json.dumps(h))==r[key+'_summary']
        print(key,h)
        for k,v in r[key].items():
            print(k,v['planner'],v['solver'],sum(x['rewritten'] for x in v['rows']))
    assert r['dev_summary']['passed']==('full' in r)
    print(r['resources'])
if __name__=='__main__':audit(json.loads(Path('recorded/summary.json').read_text()))
