"""Compute stage-specific effects from anonymous counts, without model dependencies."""
from pathlib import Path
from statistics import mean
import json

def effect(cells,metric,key):
    i=2 if key=='K-S' else 0
    eligible=[x for x in cells[i:] if x['n']]
    if not eligible:return None
    def diff(x):
        d=x[metric][key]
        return (d['plus']-d['minus'])/x['n']
    def avg(xs):
        s=[diff(x) for x in xs if x['n']]
        return round(mean(s)*100,4) if s else None
    d=[x[metric][key] for x in eligible]
    return dict(mean_pp=avg(eligible),scenes=len(eligible),states=sum(x['n'] for x in eligible),
                more=sum(x['plus'] for x in d),lost=sum(x['minus'] for x in d),
                distinct=sum(x['distinct'] for x in d),affected_scenes=sum(x['distinct']>0 for x in d),
                positive_scenes=sum(diff(x)>0 for x in eligible),negative_scenes=sum(diff(x)<0 for x in eligible),
                family_pp=[avg(cells[j:j+2]) for j in range(i,10,2)])

def compute(raw):
    cells=raw['scenes']
    assert len(cells)==10 and sum(x['n'] for x in cells)==raw['n']
    used=[x for x in cells if x['n']]
    result=dict(empty_scenes=len(cells)-len(used))
    for metric in ('opportunity','goal'):
        areas={k:effect(cells,metric,k) for k in ('K-U','K-V','K-S')}
        rates={}
        for arm in [*'UVKS','union']:
            rates[arm]=dict(n=sum(x[metric][arm] for x in used),
                          mean_pct=round(100*mean(x[metric][arm]/x['n'] for x in used),4))
        result[metric]=dict(rates=rates,paired=areas)
    result['eligible_for_further_study']=all(x and x['mean_pp']>0 for x in result['opportunity']['paired'].values())
    return result

if __name__=='__main__':
    d=Path(__file__).parent/'recorded'
    result=compute(json.loads((d/'summary.json').read_text()))
    (d/'comparison.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print(result)
