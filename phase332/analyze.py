"""Check raw anonymous pair counts without a simulator or model."""
import json
from pathlib import Path
import prepare

def verify(r):
    prepare.layout=lambda part,q:r['layouts'][q] if part=='train' else None
    fit,good,counts=prepare.select(r['sources'])
    assert fit==r['fit']
    print('projected',fit)
    for k,v in r['sources'].items():
        print(k,'by parent',[sum(x['ok'] for x in v if x['q']==q) for q in range(9)])
    if fit['advance']:
        review=prepare.check(r['dev'])
        assert r['review']==review
        print('removed',r['review'])
        for k,x in r['updates'].items():
            print(k,{f:x[f] for f in ('tokens','updates','changed_tensors','nll_before','nll_after','mean_kl','rejected')})
        if review['advance']:
            p={k:dict(both=sum(y['level'][1]==2 for y in v),first=sum(y['level'][1]>0 for y in v))
               for k,v in r['full'].items()}
            assert p==r['counts']
            assert r['advance']==all(p['C']['both']-p[k]['both']>=2 and p['C']['first']>=p[k]['first'] for k in ('N','F'))
            print('from start',p)
    print(r['resources'])

if __name__=='__main__':verify(json.loads(Path('recorded/summary.json').read_text()))
