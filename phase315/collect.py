"""Check committed markers and export only aggregate counts and anonymous outcomes."""
from pathlib import Path
import json
from common import OUT,LIMIT,N,tag,load

def stage_record(slot,level):
    key=tag(slot,level)
    src=key if level else tag('5',0)
    s=load(OUT/(src+'.sample'))
    cost=load(OUT/(src+'.sample.ok'))
    u=load(OUT/(key+'.update'))
    step=load(OUT/(key+'.update.ok'))
    assert s['stage']==u['stage']==s['family']==u['family']==level
    a=s['stats']
    assert N<=a['decisions']<=LIMIT*N and a['eligible']+a['fallback']+a['unaligned']==a['decisions']
    assert 0<=a['nonzero']==u['active']<=a['eligible']
    assert 0<=a['reweighted']<=a['nonzero'] and 0<=a['total_variation']<=a['nonzero']+1.e-6
    assert 0<=a['pre_extra']+a['command_extra']<=a['nonzero']+1.e-6
    assert 0<=a['active_tokens']<=a['tokens'] and 0<=a['candidate_positions']<=a['active_tokens']
    assert a['command_active_tokens']<=a['command_tokens']<=48*a['eligible']
    assert 0<=a['high_active']<=min(a['nonzero'],a['high_command_prob'])<=a['eligible']
    assert 0<=a['took']<=a['offered']<=N
    assert 0<=a['eligible_gain']<=a['proxy_sum']+.000001<=N+.000001
    assert bool(u['active'])==u['update']
    if a['eligible']:assert 0<=u['error_mean']<=.15 and 0<=u['error_max']<=1.5
    if u['update']:
        assert 0<=u['response']['mean_kl']<=.02 and 0<=u['halvings']<=4
        assert 0<u['norm'] and 0<u['change_norm'] and 1<=u['changed_tensors']<=32
    return dict(sample=s,update=u,sample_usage=cost,update_usage=step)

def audit(slot,level,stream):
    name=f'{slot}.{level}.{stream}'
    cells=[load(OUT/f'{name}.{i}.audit') for i in (0,8,16)]
    rows=[x for c in cells for x in c['rows']]
    assert [x['id'] for x in rows]==[f'{f}/held/{i}' for i in range(4) for f in range(6)]
    assert all(x['win'] in (0,1) and 1<=x['steps']<=50 and 0<=x['fallback']<=x['steps'] for x in rows)
    return dict(wins=[x['win'] for x in rows],fallback=[x['fallback'] for x in rows],
                offered=[x['offer'] for x in rows],steps=sum(x['steps'] for x in rows),
                tokens=sum(x['outputs'] for x in rows),seconds=sum(x['seconds'] for x in cells),
                usage=load(OUT/(name+'.score.ok')))

def gather():
    t0=int(Path('start').read_text())
    end=int(Path('deadline').read_text())
    events=[json.loads(x) for x in Path('resources.jsonl').read_text().splitlines()]
    peak=max(x['bytes'] for x in events)
    assert int(Path('guard.exit').read_text())==0 and all(v==0 for v in events[-1]['exit'].values())
    assert end-t0==64800 and t0<events[-1]['at']<end and 0<peak<39_000_000_000
    assert all(t0<load(OUT/(slot+'.done'))['at']<end for slot in '57')
    records={}
    for slot,label in [('5','U'),('7','C')]:
        records[label]=dict(stages=[stage_record(slot,j) for j in range(6)],
                 tests={f'{level}.{stream}':audit(slot,level,stream)
                        for stream in (3128800,3129800) for level in (2,6)})
    assert records['U']['stages'][0]['sample']==records['C']['stages'][0]['sample']
    return dict(arms=records,elapsed_s=events[-1]['at']-t0,disk_peak_sampled=peak)

if __name__=='__main__':print(json.dumps(gather(),allow_nan=False,separators=(',',':')))
