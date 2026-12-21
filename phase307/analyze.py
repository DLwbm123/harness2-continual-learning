"""Pure-Python recomputation on paired, anonymized held-out rows."""
from pathlib import Path
import json
from collections import Counter
from random import Random
from statistics import mean

def summarize(obj):
    rows=obj['data']
    pick=str(obj['lock']['rule']['choice'])
    assert pick in ['1','2']
    n=len(rows)
    assert n==45 and len({(t['k'],t['j']) for t in rows})==n
    scores={}
    success={}
    hits=[row['meta'] for row in rows if row['meta']['hit']]
    diagnostic={}
    for k in ['A','B','C1','D1','E1','C2','D2','E2']:
        v=[t['scores'][k] for t in rows]
        good=[int(x[0]==x[1]) for x in v]
        success[k]=good
        counts=[sum(x for x,t in zip(good,rows) if t['k']==i) for i in range(9)]
        scores[k]=dict(success=sum(good),fsr=100*mean(good),amr=100*mean(x[0]/x[1] for x in v),
                       pooled=100*sum(x[0] for x in v)/sum(x[1] for x in v),
                       calls=sum(x[2] for x in v),stop=dict(Counter(x[3] for x in v)),by_family=counts)
        stat=[h['stats'][k] for h in hits]
        diagnostic[k]=dict(token_change=sum(s['changed_first'] for s in stat),
                       output_change=sum(s['changed_output'] for s in stat),
                       action_trace_change=sum(not x[4] for x in v),
                       regenerated_diff=sum(s['changed_from_scan'] for s in stat),
                       actual_nonzero=sum(s['applied']>0 for s in stat),
                       mean_applied_norm=mean(s['applied'] for s in stat) if stat else 0,
                       max_rel_drift=max((s['drift'] for s in stat),default=0),
                       max_relative_roundoff=max((s['error']/s['requested'] for s in stat if s['requested']>0),default=0))
    def pair(a,b):
        c=[x-y for x,y in zip(success[a],success[b])]
        d=[(x-y)*20 for x,y in zip(scores[a]['by_family'],scores[b]['by_family'])]
        rng=Random(307)
        boot=sorted(mean(rng.choices(d,k=9)) for _ in range(4000))
        return dict(gain=c.count(1),loss=c.count(-1),pp=100*mean(c),
                 wins_by_family=sum(x>0 for x in d),losses_by_family=sum(x<0 for x in d),
                 family_interval=[boot[99],boot[3899]])
    pairs={'B-A':pair('B','A')}
    for i in '12':
        for a,b in [('B','C'+i),('C'+i,'A'),('D'+i,'A'),('D'+i,'B'),('D'+i,'E'+i),('E'+i,'A')]:
            pairs[a+'-'+b]=pair(a,b)
    groups={}
    for a in (0,1):
        for b in (0,1):
            ids=[j for j in range(n) if success['A'][j]==a and success['B'][j]==b]
            groups[f'A{a}B{b}']=dict(n=len(ids),**{k:sum(t[j] for j in ids) for k,t in success.items()})
    scan={}
    for c,key in enumerate(['A','B']):
        ok=[int(t['scan'][c][0]==t['scan'][c][1]) for t in rows]
        scan[key]=dict(passed=sum(ok),changed=sum(a!=b for a,b in zip(ok,success[key])))
    oracle=sum(max(u,v) for u,v in zip(success['D1'],success['D2']))
    energy=sum(t['norm']**2 for t in hits)
    frac={k:sum(t['stats'][k]['requested']**2 for t in hits)/energy if energy else None
          for k in ('D1','D2')}
    behavior=dict(hits=len(hits),reproduced=sum(t['recaptured'] for t in hits),
                  tool_turns=sum(t['tool_turn'] for t in rows),
                  scan_different_actions=sum(t['scan_different_actions'] for t in rows),
                  test_energy_fraction=frac,
                  still_split=sum(t['still_split'] for t in hits),
                  scan=scan,branches=diagnostic)
    return dict(n=n,choice=int(pick),arms=scores,pairs=pairs,groups=groups,
                behavior=behavior,oracle_D1_or_D2=oracle)

if __name__=='__main__':
    folder=Path(__file__).resolve().parent/'recorded'
    result=summarize(json.loads((folder/'summary.json').read_text()))
    (folder/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    for k,s in result['arms'].items():
        print(k,s['success'],round(s['fsr'],2),round(s['amr'],2),s['by_family'])
