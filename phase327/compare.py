"""Per-problem four-step gains and independent local fit recall, with coverage and stop criteria."""
from collections import defaultdict,Counter
from pathlib import Path
from random import Random
from statistics import mean
import json
from decisions import decision,describe,progress,ARMS,EPS

def interval(probe,ids,diff,layout,reps):
    if not reps:return None
    rng=Random(32742+int(layout))
    blocks=defaultdict(list)
    for i in ids:blocks[probe[i]['layout' if layout else 'stage']].append(diff[i])
    groups=list(blocks.values())
    draws=[]
    for _ in range(reps):
        if layout:values=[v for _ in groups for v in rng.choice(groups)]
        else:values=[rng.choice(g) for g in groups for _ in g]
        draws.append(sum(values)/len(values))
    draws.sort()
    return [draws[max(0,int(p*reps)-1)] for p in (.025,.975)]

def recall(rows):
    stats={}
    assert {r['h'] for r in rows}==set(range(4))
    for a,k in enumerate(ARMS):
        fields=defaultdict(list)
        c=Counter()
        for r in rows:
            value=r['kind'][a]
            c[['missing','good','bad','other'][value]]+=1
            fields[r['scene']].append([0.,1.,-1.,0.][value])
        stats[k]=dict(raw=c,score=mean(map(mean,fields.values())))
    return stats

def analyze(data,reps=10000):
    pairs=data['examples']
    for r in pairs:
        assert all(r[k]==v for k,v in decision(r['paths']).items())
    gate=describe(pairs)
    assert gate==data['gate']
    selected=[r for r in pairs if r['w']>0]
    counts=Counter(r['scene'] for r in selected)
    out=dict(gate=gate,selected_by_scene=counts,passed=False,
             immediate=sum(abs(r['first_diff'])>EPS for r in selected),
             delayed=sum(abs(r['first_diff'])<=EPS for r in selected))
    if not gate['admitted']:
        assert 'contrast' not in data and 'trials' not in data
        return out
    fit=recall(data['recall'])
    assert len(data['recall'])==4*gate['selected']
    probe=data['probe']
    assert len(probe)==20 and [r['scene'] for r in probe]==list(range(20))
    later=[i for i,z in enumerate(probe) if z['stage'] in (2,3,5)]
    assert len(later)==12
    allids=list(range(20))
    groups={j:[i for i in allids if probe[i]['stage']==j] for j in (0,1,2,3,5)}
    assert all(len(ids)==4 for ids in groups.values())
    seq=defaultdict(list)
    for r in data['trials']:seq[r['scene'],r['h']].append(r)
    assert all(sorted(r['i'] for r in seq[i,0])==sorted(r['i'] for r in seq[i,1]) for i in allids)
    def average(i,h,fn):
        vals=[fn(z) for z in seq[i,h]]
        return mean(vals) if vals else 0.
    def table(fn):
        streams=[{i:average(i,h,fn) for i in allids} for h in (0,1)]
        values={i:mean(t[i] for t in streams) for i in allids}
        def metric(ids):return mean(values[i] for i in ids)
        return dict(later=metric(later),all=metric(allids),
                    streams=[mean(t[i] for i in later) for t in streams],
                    by_family={j:metric(ids) for j,ids in groups.items()},
                    omit={j:metric([i for i in later if i not in groups[j]]) for j in (2,3,5)},
                    earlier=metric(groups[0]),current=metric(groups[1]),
                    positive=sum(values[i]>EPS for i in later),negative=sum(values[i]<-EPS for i in later)),values
    absolute={}
    effects={}
    for a,k in enumerate(ARMS):
        levels,_=table(lambda r:progress(r['gain'][a]))
        levels['truncated']=sum(r['usable'][a]<4 for r in data['trials'])
        absolute[k]=levels
        if k=='N':continue
        test,values=table(lambda r:progress(r['gain'][3])-progress(r['gain'][a]))
        def matched(r):
            n=min(r['usable'][3],r['usable'][a])
            return progress(r['gain'][3],n)-progress(r['gain'][a],n)
        common,_=table(matched)
        subset=[r for r in data['trials'] if r['scene'] in later]
        test.update(common=common['later'],family_interval=interval(probe,later,values,False,reps),
                    layout_interval=interval(probe,later,values,True,reps),n=len(subset),
                    different=sum(r['first'][3]!=r['first'][a] for r in subset))
        effects['N-'+k]=test
    tested=[effects['N-'+k] for k in 'RC']
    checks=dict(streams=all(x>EPS for p in tested for x in p['streams']),
                initial=effects['N-B']['later']>EPS,omit=all(min(p['omit'].values())>=-EPS for p in tested),
                earlier=effects['N-R']['earlier']>=-EPS,current=effects['N-R']['current']>=-EPS,
                matched=all(p['common']>EPS for p in tested),
                recall=all(fit['N']['score']>fit[k]['score']+EPS for k in 'RC'))
    out.update(recall=fit,positions=len(data['trials'])//2,empty=sum(not seq[i,0] for i in allids),
               absolute=absolute,effects=effects,checks=checks,passed=all(checks.values()))
    return out

def coverage_diagnostics(pairs):
    """Post-run accounting only. Never change the gate, weights or selected examples."""
    def signed(x):
        return 0 if abs(x)<=EPS else 1 if x>0 else -1
    def directions(r,h,discount=True):
        v=[]
        for p in r['paths']:
            gains=[p['first'],*p['gain']]
            v.append(progress(gains,h) if discount else sum(gains[:h]))
        return [signed(v[i+1]-v[i]) for i in (0,2)]
    complete=[r for r in pairs if r['case']!='cut']
    selected=[r for r in complete if r['w']>0]
    def stable(r,h):
        a,b=directions(r,h)
        return a==b!=0
    nodiscount=Counter()
    for r in selected:
        goal=1 if r['case']=='switch' else -1
        match=directions(r,4,False)
        if match==[goal,goal]:nodiscount['same']+=1
        elif match==[0,0]:nodiscount['both_tie']+=1
        elif sorted(match)==sorted([0,goal]):nodiscount['one_tie']+=1
        else:nodiscount['other']+=1
    ties=[r for r in complete if r['case']=='tie']
    return dict(
        candidates=len(pairs),candidate_parents=len({r['scene'] for r in pairs}),
        cut_paths=sum(p['usable']<3 for r in pairs for p in r['paths']),
        cuts_per_pair=Counter(sum(p['usable']<3 for p in r['paths']) for r in pairs),
        complete_pairs=len(complete),
        no_progress_both_streams=sum(not any(p['first'] or any(p['gain']) for p in r['paths']) for r in ties),
        one_stream_ties=sum(directions(r,4).count(0)==1 for r in ties),
        stable_at_horizon=[sum(stable(r,h) for r in complete) for h in range(1,5)],
        selected_without_discount=nodiscount)

if __name__=='__main__':
    folder=Path(__file__).resolve().parent/'recorded'
    data=json.loads((folder/'summary.json').read_text())
    z=analyze(data)
    z['posthoc']=coverage_diagnostics(data['examples'])
    (folder/'comparison.json').write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
    print(z['gate'],z['passed'],z.get('checks'))
