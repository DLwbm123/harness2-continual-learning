"""Retrospective audit on closed 338 development trajectories before first recovery."""
import json
from pathlib import Path
from collections import Counter
from advice import _track

def audit(root=Path('../trial338')):
    def load(name):return json.loads((root/name).read_text())
    fmt=load('form.json')
    affected=set()
    result={}
    for k in 'JTHB':
        c=Counter()
        first=Counter()
        for offset in range(0,27,8):
            for r in load('output/'+k+str(offset)+'.json')['rows']:
                fixes=r['fixes']
                n=fixes[0] if fixes else len(r['steps'])
                row=r['summary']
                assert row['original']['n']==n
                c['took_two']+=row['original']['take2']
                obj,dest=r['goal'].split()[2],r['goal'].split()[-1].rstrip('.')
                if not fixes:continue
                c['affected']+=1
                z=r['steps'][n]
                pre=r['steps'][:n]
                _,placed,held,*_=_track(pre,z['menu'])
                done={a:p for a,p in placed.items() if a.startswith(obj+' ') and p.startswith(dest+' ')}
                if not (held.startswith(obj+' ') and done and held not in done):continue
                c['post']+=1
                c['just_took']+=int(bool(pre) and pre[-1]['act'].startswith('take '+obj+' '))
                c['moved_toward_first']+=int(any(z['act']=='go to '+p for p in done.values()))
                c['success']+=row['fixed']['same']
                note=r['notes'][n]
                first['short' if note==fmt.format(obj,dest) else 'other' if note else 'original']+=1
                affected.add((row['q'],tuple(s['act'] for s in pre)))
        result[k]=dict(counts=dict(c),directives=dict(first))
    return dict(arms=result,unique=len(affected),parents=len({q for q,seq in affected}))
