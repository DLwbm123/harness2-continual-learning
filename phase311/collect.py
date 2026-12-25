"""Only export anonymous binary episode scores and batch-level diagnostics."""
from pathlib import Path
import math,json,re

o=Path('output')
def encode(name,keys):
    p=json.loads((o/(name+'.json')).read_text())
    rows=p['rows']
    assert p['n']==len(keys)==len(set(keys)) and p['key']==name
    assert keys==[row['id'] for row in rows]
    assert p['win']==sum(r['win'] for r in rows)
    assert all(r['win'] in (0,1) and 1<=r['steps']<=50 for r in rows)
    return {r['id']:str(r['win']) for r in rows}

def endpoint(data):
    assert len(data)==120
    def matrix(k,n):
        return [''.join(data[f'{f}/{k}/{i}'] for i in range(n)) for f in range(6)]
    return dict(transfer=matrix('held',14),retention=matrix('probe',6))

def row(name,f):
    return ''.join(encode(name,[f'{f}/probe/{i}' for i in range(6)]).values())

columns=('active final_active decisions offsets argmax_flips norm max_error avg placements nonzero '
         'positive_weight optimistic_tail bank_size bank_groups without_guide with_guide step_kl '
         'step_probes step_flips backoffs lr effective_lr next_lr tokens allocated').split()

def batch(r,a,terminal=('A',)):
    assert r['arm']==a and 0<=r['active']<=4
    assert 0<=r['max_error']<=.002 and r['norm']>=0
    assert 0<=r['step_kl']<=.02 and 0<=r['step_flips']<=r['step_probes']
    assert 0<=r['optimistic_tail']<=r['positive_weight']<=r['nonzero']<=r['decisions']<=800
    assert 0<=r['argmax_flips']<=r['offsets']<=r['decisions']
    assert 0<=r['bank_groups']<=4 and 0<=r['bank_size']<=12*r['stage']
    assert (r['active']>0)==(r['norm']>0)==(r['step_probes']>0)
    if a in ('A','D') or not r['bank_size']:assert r['offsets']==0
    if a not in terminal:assert r['optimistic_tail']==0
    scores=r['returns']
    assert len(scores)==16 and all(0<=v<=1 for v in scores)
    assert abs(sum(scores)/16-r['avg'])<1e-5
    assert r['final_active']==sum(len(set(scores[i:i+4]))>1 for i in range(0,16,4))
    assert abs(r['avg']-(r['with_guide']+r['without_guide'])/2)<1e-6
    record=[r[k] for k in columns]+[sum(v>0 for v in scores),sum(v>.99999 for v in scores)]
    assert all(math.isfinite(n) for n in record)
    return [round(n,10) if isinstance(n,float) else n for n in record]

def export(pairs=('AP','DM'),terminal=('A',)):
    assert Path('guard.exit').read_text().strip()=='0'
    st,cut=[int(Path(p).read_text()) for p in ('start','deadline')]
    resources=[json.loads(x) for x in Path('resources.jsonl').read_text().splitlines()]
    peak=max(v['bytes'] for v in resources)
    assert all(k==0 for k in resources[-1]['exit'].values())
    assert (cut-st)==82800 and st<resources[-1]['at']<cut and peak<39_000_000_000
    manifest=json.loads(Path('cohort.json').read_text())
    assert len(manifest)==6
    assert all([len(d[k]) for k in ('fit','probe','held')]==[24,6,14] for d in manifest)
    assert len({p.split('/')[0] for d in manifest for k in ('fit','probe','held') for p in d[k]})==264
    ids=[f'{f}/probe/{i}' if i<6 else f'{f}/held/{i-6}' for i in range(20) for f in range(6)]
    base=endpoint({**encode('base5',ids[:60]),**encode('base7',ids[60:])})
    result=dict(families=[z['family'] for z in manifest],before=base,columns=columns+['positive','full'],
                disk_peak_sampled=peak,elapsed_s=round(resources[-1]['at']-st,1),arms={})
    for card,names in zip('57',pairs):
        assert (o/(card+'.done')).is_file()
        log=Path('worker'+card+'.log').read_text()
        for a in names:
            assert st<float((o/(a+'.done')).read_text())<cut
            metrics=endpoint(encode(a+'.final',ids))
            attempts=[json.loads(z) for z in (o/(a+'.jsonl')).read_text().splitlines()]
            assert all(st<=r['at']<cut for r in attempts)
            lookup={(r['stage'],r['batch']):r for r in attempts}
            assert set(lookup)=={(s,b) for s in range(12) for b in range(3)}
            stage_rows=[lookup[k] for k in sorted(lookup)]
            assert all(r['tokens']<w['tokens'] for r,w in zip(stage_rows,stage_rows[1:]))
            scores=[row(f'{a}.block{f:02}',f%6) for f in range(12)]
            mid=[row(f'{a}.cycle{f:02}',f) for f in range(6)]
            durations=[float(re.findall(r' stage '+a+' '+str(f)+r' ([\d.]+)',log)[-1]) for f in range(12)]
            metrics.update(first=scores[:6],second=scores[6:],mid=mid,train=[batch(r,a,terminal) for r in stage_rows],
                           stage_s=durations,recorded_attempts=len(attempts),
                           decisions_including_retries=sum(r['decisions'] for r in attempts),
                           final_audit_s=round(json.loads((o/(a+'.final.json')).read_text())['seconds'],1))
            result['arms'][a]=metrics
    return result
if __name__=='__main__':print(json.dumps(export(),separators=(',',':'),allow_nan=False))
