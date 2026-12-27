"""Contrasts on training opportunities and full development tasks are kept separate."""
from collections import Counter
import json
from pathlib import Path
import runpy
from rules import empty,mean,scenes,switches,verify

ROOT=Path(__file__).resolve().parent
prior=runpy.run_path(str(ROOT.parent/'phase316'/'compare.py'))
read,base,pair,retention,interval=[prior[k] for k in ('read','base','pair','retention','family_interval')]

def records(groups):
    all_events=[e for batch in groups for e in batch]
    show=[e for e in all_events if e['used']]
    hide=[e for e in all_events if not e['used']]
    def estimate(key):
        return mean([mean([key(e) for e in batch]) for batch in groups]) if groups else None
    vs_never=estimate(lambda e:e['delta']*e['used'])
    vs_always=estimate(lambda e:-e['delta']*(not e['used']))
    used_changes=sum(e['changed'] for e in show)
    skipped_changes=sum(e['changed'] for e in hide)
    return dict(scenes=len(groups),events=len(all_events),valid=sum(e['valid'] for e in all_events),
                used=len(show),unused=len(hide),changed_used=used_changes,changed_unused=skipped_changes,
                better=sum(e['delta']>1.e-9 for e in all_events),worse=sum(e['delta']<-1.e-9 for e in all_events),
                censored=sum(e['censored'] for e in all_events),vs_never=vs_never,vs_always=vs_always,
                original=estimate(lambda e:e['original']),revised=estimate(lambda e:e['revised']),
                selected=estimate(lambda e:e['revised'] if e['used'] else e['original']),
                supports_choice=bool(used_changes and skipped_changes and vs_never>0 and vs_always>0))

def mechanism(rec,fixed):
    table=empty()
    groups=[]
    trend=[]
    usage=Counter()
    for i,r in enumerate(rec['stages']):
        s=r['sample']
        a=s['stats']
        assert s['rule']==verify(s['events'],table,fixed)
        table=s['rule']['after']
        current=list(scenes(s['events']))
        trend.append(dict(stage=i+1,enabled=s['rule']['enabled'],prior=s['rule']['values'],
                          next=switches(table,fixed),summary=records(current)))
        if i:groups.extend(current)
        usage.update({k:a[k] for k in ('tokens','decisions','simulator_steps','nonzero','fallback','active_tokens')})
        usage.update({k+'_tokens':v['tokens'] for k,v in a['calls'].items()})
        usage['updates']+=int(r['update']['update'])
    assert rec['enabled']==switches(table,fixed)
    z=dict(later=records(groups),trend=trend,usage=usage)
    for key in ('censored','uncensored','immediate','return'):
        def use(e):
            if key=='censored':return e['censored']
            if key=='uncensored':return not e['censored']
            return e['context']==key
        subset=[[e for e in batch if use(e)] for batch in groups]
        z[key]=records([g for g in subset if g])
    return z

def compute(raw):
    arms=raw['arms']
    mech={k:mechanism(v,k=='F') for k,v in arms.items()}
    z=dict(mechanism=mech)
    if not raw['cases']:return z
    prev=read(ROOT.parent/'phase315/recorded/summary.json')['arms']['U']
    ctr=[('H6','F6'),('H6','U6'),('H6','B'),('F6','U6'),('F6','B'),('U6','B')]
    if [6,'on'] in raw['cases']:ctr.extend([('Hon','H6'),('Fon','F6'),('Hon','Fon')])
    diffs={a+'-'+b:[] for a,b in ctr}
    by={}
    for seed,source in [(3128800,'312b'),(3129800,'312c')]:
        initial=base(read(ROOT.parent/f'phase{source}/recorded/summary.json'))
        rows={'B':{k:v[:24] for k,v in initial.items()}}
        for j in (2,6):rows['U'+str(j)]=prev['tests'][f'{j}.{seed}']
        for label,rec in arms.items():
            for j,mode in raw['cases']:
                name=label+('on' if mode=='on' else str(j))
                rows[name]=rec['tests'][f'{j}.{seed}.{mode}']
        summary={}
        for label,r in rows.items():
            v=r['wins']
            assert len(v)==len(r['fallback'])==24 and set(v)<={0,1}
            summary[label]=dict(success=sum(v),pct=round(100*sum(v)/24,3),families=[sum(v[f::6]) for f in range(6)],
                                any_fallback=sum(bool(x) for x in r['fallback']))
        tests={}
        for a,b in ctr:
            key=a+'-'+b
            x,y=rows[a]['wins'],rows[b]['wins']
            diff=[l-r for l,r in zip(x,y,strict=True)]
            diffs[key].append(diff)
            tests[key]=dict(**pair(x,y,range(24)),by_family=[sum(diff[f::6]) for f in range(6)],
                            flips_with_fallback=sum(d!=0 and bool(rows[a]['fallback'][i] or rows[b]['fallback'][i])
                                                    for i,d in enumerate(diff)))
        by[str(seed)]=dict(counts=summary,paired=tests)
        if [2,'off'] in raw['cases']:by[str(seed)]['retention']={k:retention(rows,k) for k in ('U','F','H')}
    result={}
    for k,(a,b) in diffs.items():
        net=[sum(a[f::6])+sum(b[f::6]) for f in range(6)]
        c=Counter(zip(a,b,strict=True))
        result[k]=dict(mean_pp=round(sum(net)*100/48,3),same_gain=c[1,1],same_loss=c[-1,-1],
                       opposite=c[1,-1]+c[-1,1],net_family_per_run=[v/2 for v in net],
                       family_interval_pp=interval(net,48))
    gate=all(v['paired'][k]['pp']>0 for v in by.values() for k in ('H6-F6','H6-U6'))
    return dict(**z,streams=by,overall=result,positive_both=gate)

if __name__=='__main__':
    z=compute(read(ROOT/'recorded/summary.json'))
    (ROOT/'recorded/comparison.json').write_text(json.dumps(z,allow_nan=False,indent=2)+'\n')
    print(z['mechanism']['H']['later'],z.get('positive_both'))
