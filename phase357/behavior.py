"""Decompose paired behavioral changes by the progress at the first differing valid command."""
from collections import Counter,defaultdict
import json
from pathlib import Path
def flux():
    from io328 import read,out
    from records import credit
    from chain import row
    from measure import ARMS
    z=read(out('report'))
    assert Path('guard.exit').read_text().strip()=='0'
    if not z['proof']['choice']['ready']:return {}
    results={};base={}
    for tag in ARMS:
        parts=Counter();shifts=defaultdict(Counter);inter=Counter()
        for e in read(out('new'+tag)):
            hist=[];key=e['q'],e['rep'];best=0;levels=[];seen=set()
            if tag=='G4':base[key]=e
            for x in e['steps']:
                if not x['valid']:break
                a=x['act'];w=a.split()
                v=credit(e['goal'],hist)
                if v==1:
                    parts['held']+=1
                    dst=e['goal'].rstrip(' .!').split()[-1]
                    ready=any(s.split()[0]in('move','put')and s.split()[-2]==dst for s in x['menu'])
                    parts['walk']+=int(w[0]=='go')
                    parts['available']+=int(ready)
                    parts['leave']+=int(ready and w[0]=='go')
                    parts['place']+=int(ready and w[0]in ('move','put')and w[-2]==dst)
                if w[0]=='go':
                    parts['visits']+=1;parts['repeat']+=int(a in seen);seen.add(a)
                hist.append(a);u=credit(e['goal'],hist);levels.append(u)
            for s in range(1,5):parts['reach'+str(s)]+=int(max(levels,default=0)>=s)
            if tag=='G4':continue
            other=base[key];prefix=[];name='same'
            for b,a in zip(other['steps'],e['steps']):
                if not a['valid']or not b['valid']:name='censored';break
                if b['act']!=a['act']:
                    name=str(credit(e['goal'],prefix))
                    if a['act'].startswith('go '):
                        inter['into_walk']+=1
                        inter['walk_from_other']+=int(not b['act'].startswith('go '))
                    elif b['act'].startswith('go '):inter['out_of_walk']+=1
                    break
                prefix.append(a['act'])
            gain=row(e)['clean']-row(other)['clean']
            shifts[name].update(dict(n=1,net=gain))
        if tag!='G4':assert sum(t['net']for t in shifts.values())==z['paired']['E'][tag+'_G4']['delta']
        results[tag]=dict(parts=parts,shifts=shifts,inter=inter)
    return results
if __name__=='__main__':
    d=Path(__file__).resolve().parent/'recorded'
    print(json.loads((d/'behavior.json').read_text()).get('P',{}))
