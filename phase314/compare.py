"""Separate natural-language action response from the optional, very small success-rate check."""
from pathlib import Path
from common import save,load

def compare(record,prior):
    out={'orders':{}}
    for name,stages in record['stages'].items():
        item=dict(stages=len(stages),updates=sum(s['update']['update'] for s in stages))
        if len(stages)==2:
            audit=stages[1]['sample']['shadow']
            shift=stages[1]['update']['carry']
            item.update(repeat=audit['repeat'],inherited=audit['inherited'],matched_logits=shift)
            item['detectable_carry']=bool(stages[0]['update']['update'] and shift and shift['mean_kl']>1e-8)
        out['orders'][name]=item
    if 'scores' in record:
        assert prior['tags'][0]=='success'
        base=prior['cells']['BG']
        select=lambda a:[a[f][i] for i in range(2) for f in range(6)][:8]
        b=[int(x=='0') for x in select(base['stage'])]
        any_b=[int(x) for x in select(base['any_fallback'])]
        out['start']=dict(correct=sum(b),n=len(b),wins=b,any_fallback=any_b)
        for name,z in record['scores'].items():
            v=z['wins']
            d=[x-y for x,y in zip(v,b,strict=True)]
            clean=[t for t,y,u in zip(d,any_b,z['fallback'],strict=True) if not y and not u]
            out['orders'][name]['evaluation']=dict(correct=sum(v),n=len(v),gained=d.count(1),lost=d.count(-1),
                          change_pp=100*sum(d)/len(d),any_fallback=sum(x>0 for x in z['fallback']),
                          neither=len(clean),gained_neither=clean.count(1),lost_neither=clean.count(-1))
    return out

if __name__=='__main__':
    base=Path(__file__).resolve().parent
    data=load(base/'recorded/summary.json')
    prior=load(base.parent/'phase312c/recorded/summary.json') if 'scores' in data else None
    result=compare(data,prior)
    save(base/'recorded/comparison.json',result)
    print(result)
