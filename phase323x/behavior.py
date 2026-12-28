"""Recompute descriptions of the action support on the fixed sample. No gate or selection here."""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
import json

def analyze(raw,extra):
    cases=raw['corpus']['cases']
    index=lambda r:(r['update'],r['i'],r['h'])
    selected={index(r):r['choices'] for r in extra['records']}
    assert len(selected)==len(extra['records'])==len(raw['rows'])
    output={}
    stage={}
    for a,label in enumerate('LJPN'):
        table=defaultdict(Counter)
        both=defaultdict(list)
        for r in raw['rows']:
            used=r['cmd'][a]
            kind=selected[index(r)][a]
            assert (used==-1)==(kind==0) and (used==0)==(kind==1)
            ref=cases[r['i']]['opposite']
            if kind in [1,2]:assert r['o'][a]==int(kind==1+ref)
            both[r['update'],r['i']].append(r['o'][a])
            for key in ('all','alternative' if ref else 'original'):
                z=table[key]
                z['trials']+=1
                z['preferred']+=int(kind==1+ref)
                z['dispreferred']+=int(kind==2-ref)
                z['other']+=int(kind==3)
                z['other_hits']+=int(kind==3 and r['o'][a])
                z['missing']+=int(kind==0)
                z['hits']+=r['o'][a]
        for z in table.values():
            assert z['trials']==z['preferred']+z['dispreferred']+z['other']+z['missing']
            assert z['hits']==z['preferred']+z['other_hits']
        assert all(len(x)==2 for x in both.values())
        output[label]=dict(summary=table,repeated=Counter(sum(x) for x in both.values()))
    for r in raw['parts']:
        rates={}
        for k,point in zip('LJPN',r['read'],strict=True):
            rates[k]=dict(main_reduction=[a-b for a,b in zip(r['old_losses'],point['losses'],strict=True)],
                          fit=[mean(y) for y in zip(*point['train'],strict=True)])
        stage[r['stage']]=rates
    return dict(generation=output,losses=stage)

if __name__=='__main__':
    folder=Path(__file__).resolve().parent/'recorded'
    x=analyze(*(json.loads((folder/(key+'.json')).read_text()) for key in ('summary','support')))
    (folder/'behavior.json').write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
    print(x['generation'])
