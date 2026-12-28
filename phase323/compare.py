"""Use the problem, not the path, as the unit of resampling. Two streams share each fitted model."""
from collections import Counter,defaultdict
from statistics import mean
from random import Random
from pathlib import Path
import json
from rules import order

def counts(a,b):
    z=Counter(zip(a,b,strict=True))
    return dict(total=len(a),left=sum(a),right=sum(b),gained=z[1,0],lost=z[0,1],
                pp=100*(sum(a)-sum(b))/len(a) if a else None)

def ci(data,groups,stratified):
    rng=Random(32342 if stratified else 32343)
    blocks=defaultdict(list)
    for row,g in zip(data,groups,strict=True):blocks[g].append(row)
    values=list(blocks.values())
    assert len(data)==24
    estimates=[]
    for _ in range(10000):
        if stratified:sample=[rng.choice(block) for block in values for _ in block]
        else:sample=[x for _ in values for x in rng.choice(values)]
        estimates.append(100*sum(sample)/len(sample))
    estimates.sort()
    return [estimates[249],estimates[9749]]

def pair(a,b,family,layout):
    score=lambda arm,subset:[arm[s][i] for i in subset for s in range(2)]
    def summary(subset):return counts(score(a,subset),score(b,subset))
    n=len(a[0])
    assert n==24
    d=[tuple(a[s][i]-b[s][i] for s in range(2)) for i in range(n)]
    m=[mean(r) for r in d]
    out=dict(pooled=summary(range(n)),streams=[counts(x,y) for x,y in zip(a,b,strict=True)],
             old=summary(range(8)),later=summary(range(8,24)),robust_gain=d.count((1,1)),
             robust_loss=d.count((-1,-1)),opposite=sum(x*y<0 for x,y in d),
             by_family=[summary([i for i,x in enumerate(family) if x==j]) for j in range(6)],
             omit_family=[summary([i for i,x in enumerate(family) if x!=j]) for j in range(6)],
             ci_family=ci(m,family,True),ci_layout=ci(m,layout,False))
    return out

def retention(early,mid,end):
    triples=[list(zip(a[:8],b,c[:8],strict=True)) for a,b,c in zip(early,mid,end,strict=True)]
    def report(rows):
        n=Counter(rows)
        gained=n[0,1,1]+n[0,1,0]
        return dict(n=len(rows),start=sum(a for a,b,c in rows),second=sum(b for a,b,c in rows),
                    final=sum(c for a,b,c in rows),acquired=gained,kept=n[0,1,1],lost_new=n[0,1,0],
                    lost_original=n[1,1,0],kept_rate=n[0,1,1]/gained if gained else None,
                    fixed=n[0,0,1]+n[1,0,1],broken=n[1,1,0]+n[0,1,0],
                    patterns={''.join(map(str,k)):v for k,v in n.items()})
    return dict(streams=[report(r) for r in triples],pooled=report(triples[0]+triples[1]),
                both=report([x for x,y in zip(*triples,strict=True) if x==y]))

def analyze(raw):
    family=raw['family']
    assert family==[j for j,q in order()] and len(raw['layout'])==24
    results={(r['name'],r['h']):r['rows'] for r in raw['scored']}
    assert len(results)==18 and sum(len(x) for x in results.values())==304
    matrix={k:[[r['win'] for r in results[k,h]] for h in range(2)]
            for k in sorted({name for name,h in results})}
    totals={k:dict(per_stream=list(map(sum,seq)),n=sum(map(len,seq)),correct=sum(map(sum,seq)),
                   changed=sum(v!=u for v,u in zip(*seq,strict=True))) for k,seq in matrix.items()}
    comp={b:pair(matrix['M6'],matrix[b],family,raw['layout']) for b in ('R6','G6','F6','B0')}
    old={a:retention(matrix['B0'],matrix[a+'2'],matrix[a+'6']) for a in 'RMFG'}
    both=[]
    for s in range(2):
        common=[i for i in range(8) if not matrix['B0'][s][i] and matrix['M2'][s][i] and matrix['R2'][s][i]]
        both.append(counts(*[[matrix[a+'6'][s][i] for i in common] for a in 'MR']))
    stable=[i for i in range(8) if all(not matrix['B0'][s][i] and matrix['M2'][s][i] and matrix['R2'][s][i] for s in range(2))]
    stable_counts=counts(*[[int(all(matrix[a+'6'][s][i] for s in range(2))) for i in stable] for a in 'MR'])
    scope=[]
    for h in range(2):
        for mark in (0,1):
            initial=[r['id'] for r in results['B0',h] if r['win'] and r['exposed']==mark]
            scope.append(dict(stream=h,exposed=mark,n=len(initial),
                              **{a+'_loss':sum(not matrix[a+'6'][h][i] for i in initial) for a in 'RM'}))
    shared,=[r for r in raw['training'] if r['shared']]
    summary={}
    for a in 'RMFG':
        seq=[shared]+[r for r in raw['training'] if not r['shared'] and r['arm']==a]
        assert [r['stage'] for r in seq]==list(range(6))
        summary[a]=dict(updates=sum(int(r['learn']['update']) for r in seq),
                        teaching_by_stage=[r['learn']['used'] for r in seq],
                        stats=sum((Counter(r['stats']) for r in seq),Counter()),
                        decisions=sum(r['actor']['decisions'] for r in seq),
                        replay_steps=sum(r['replay_steps'] for r in seq),
                        tokens=sum(r['actor']['tokens']+r['shadow_tokens'] for r in seq),
                        active_rl_tokens=sum(r['actor']['active_tokens'] for r in seq),
                        pair_command_tokens=sum(r['learn'].get('aux',{}).get('command_tokens',0) for r in seq),
                        pair_context_tokens=sum(r['learn'].get('aux',{}).get('context_tokens',0) for r in seq),
                        train_serial_seconds=sum(c['elapsed'] for r in seq for c in r['resources'].values()))
    sub=summary['M']
    m=comp['R6']
    taught=[r for r in raw['training'] if r['arm']=='M' and r['learn']['used']>0]
    gate=dict(streams=all(w['left']>w['right'] for w in m['streams']),
              aggregate=m['pooled']['left']-m['pooled']['right']>=2,
              other_arms=all(z['pooled']['left']>z['pooled']['right'] for z in comp.values()),
              late=m['later']['left']>m['later']['right'],
              omission=all(w['left']>=w['right'] for w in m['omit_family']),
              teaching=len(taught)>=2,filtered=sub['stats']['ungated']>sub['stats']['taught'],
              response=any(r['learn']['aux']['pair_norm']>0 and r['learn']['aux']['shadow_changed_tensors']>0
                           and abs(r['learn']['aux']['margin_change'])>1.e-7
                           and r['learn']['change_norm']>0 for r in taught))
    return dict(gate=gate,pass_all=all(gate.values()),totals=totals,versus=comp,old=old,common=both,
                common_both=stable_counts,scope=scope,training=summary)

if __name__=='__main__':
    root=Path(__file__).resolve().parent/'recorded'
    ans=analyze(json.loads((root/'summary.json').read_text()))
    (root/'comparison.json').write_text(json.dumps(ans,indent=2,allow_nan=False)+'\n')
    print(ans['pass_all'],ans['gate'])
