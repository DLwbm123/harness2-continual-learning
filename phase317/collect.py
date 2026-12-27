"""Verify stage boundaries and summarize numeric evidence without sending trajectories."""
from collections import Counter
from pathlib import Path
import json
from common import OUT,N,LIMIT,load,tag
from rules import empty,switches,verify

SEEDS=(3128800,3129800)
CASES=((6,'off'),(2,'off'),(6,'on'))

def training(slot):
    records=[]
    prior=empty()
    for level in range(6):
        key=tag(slot,level)
        src=key if level else tag('5',0)
        s=load(OUT/(src+'.sample'))
        u=load(OUT/(key+'.update'))
        assert s['stage']==u['stage']==s['family']==u['family']==level
        a=s['stats']
        assert N<=a['decisions']<=LIMIT*N and a['eligible']+a['fallback']+a['unaligned']==a['decisions']
        assert 0<=a['nonzero']==u['active']<=a['eligible']
        assert a['decisions']<=a['simulator_steps']<=2*N*LIMIT
        assert a['active_tokens']<=a['tokens']==sum(k['tokens'] for k in a['calls'].values())
        assert 0<=a['took']<=a['offered']<=N and 0<=a['proxy_sum']<=N+.000001
        assert len(s['events'])<=N and s['rule']==verify(s['events'],prior,slot=='5')
        prior=s['rule']['after']
        assert bool(u['active'])==u['update']
        if a['eligible']:assert 0<=u['error_mean']<=.15 and 0<=u['error_max']<=1.5
        if u['update']:
            assert 0<=u['response']['mean_kl']<=.02 and 0<=u['halvings']<=4
            assert 0<u['norm'] and 0<u['change_norm'] and 1<=u['changed_tensors']<=32
        records.append(dict(sample=s,update=u,sample_usage=load(OUT/(src+'.sample.ok')),
                            update_usage=load(OUT/(key+'.update.ok'))))
    assert (OUT/(slot+'.trained')).exists()
    return records,switches(prior,slot=='5')

def audit(slot,level,stream,mode,enabled):
    name=f'{slot}.{level}.{stream}.{mode}'
    cells=[load(OUT/f'{name}.{i}.audit') for i in (0,8,16)]
    reuse=mode=='on' and not any(enabled.values())
    extras=Counter()
    for c in cells:
        assert c['reused']==reuse
        extras.update(c.get('extra',{}))
    if mode=='on' and not reuse:
        assert 0<=extras['changed']<=extras['valid']<=extras['enabled']<=extras['events']<=24
        assert extras['events']==extras['immediate']+extras['return']
        assert extras['enabled']==sum(extras[k] for k,v in enabled.items() if v)
    else:assert not extras
    rows=[x for c in cells for x in c['rows']]
    assert [x['id'] for x in rows]==[f'{f}/held/{i}' for i in range(4) for f in range(6)]
    assert all(x['win'] in (0,1) and 1<=x['steps']<=50 and 0<=x['fallback']<=x['steps'] for x in rows)
    assert extras['outputs']<=sum(x['outputs'] for x in rows)
    return dict(wins=[x['win'] for x in rows],fallback=[x['fallback'] for x in rows],
                offered=[x['offer'] for x in rows],steps=sum(x['steps'] for x in rows),
                tokens=sum(x['outputs'] for x in rows),seconds=sum(x['seconds'] for x in cells),
                usage=load(OUT/(name+'.score.ok')),extra=extras,reused=reuse)

def gather(state='finished'):
    t0=int(Path('start').read_text())
    end=int(Path('deadline').read_text())
    events=[json.loads(x) for x in Path('resources.jsonl').read_text().splitlines() if x.endswith('}')]
    peak=max(x['bytes'] for x in events)
    assert state in ('finished','trained','primary','interrupted')
    if state=='finished':
        assert int(Path('guard.exit').read_text())==0 and all(v==0 for v in events[-1]['exit'].values())
        assert all(t0<load(OUT/(slot+'.done'))['at']<end for slot in '57')
    assert end-t0==82800 and t0<events[-1]['at']<end and 0<peak<39_000_000_000
    records={}
    for slot,label in [('5','F'),('7','H')]:
        stages,enabled=training(slot)
        records[label]=dict(stages=stages,enabled=enabled,tests={})
    assert records['F']['stages'][0]['sample']==records['H']['stages'][0]['sample']
    cases=[]
    for level,mode in CASES:
        if state=='trained' or (state=='primary' and cases):break
        complete=all((OUT/f'{s}.{level}.{seed}.{mode}.score.ok').exists() for s in '57' for seed in SEEDS)
        if not complete and state=='interrupted':break
        assert complete
        cases.append([level,mode])
        for slot,label in [('5','F'),('7','H')]:
            rec=records[label]
            for seed in SEEDS:
                result=audit(slot,level,seed,mode,rec['enabled'])
                if result['reused']:
                    ref=rec['tests'][f'{level}.{seed}.off']
                    assert all(ref[k]==result[k] for k in ('wins','fallback','offered','steps','tokens'))
                rec['tests'][f'{level}.{seed}.{mode}']=result
    return dict(state=state,cases=cases,arms=records,elapsed_s=events[-1]['at']-t0,disk_peak_sampled=peak)

if __name__=='__main__':print(json.dumps(gather(),allow_nan=False,separators=(',',':')))
