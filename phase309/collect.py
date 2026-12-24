"""Validate a finished two-slot run and export only anonymous scores and counts."""
from pathlib import Path
import json, math, re

root=Path('output')
def read(name):
    return json.loads((root/name).read_text())

def history(path):
    return [json.loads(row) for row in path.read_text().splitlines() if row.strip()]

def pack(name, expected):
    obj=read(name+'.json')
    rows=obj['rows']
    assert obj['key']==name and [r['id'] for r in rows]==expected
    assert len(expected)==len(set(expected))==len(rows)==obj['n']
    assert sum(x['win'] for x in rows)==obj['win']
    assert all(x['win'] in (0,1) and 1<=x['steps']<=50 for x in rows)
    return {x['id']:x['win'] for x in rows}

def grid(results,kind,n):
    return [''.join(str(results[f'{f}/{kind}/{i}']) for i in range(n)) for f in range(6)]

def endpoint(results):
    assert len(results)==120
    return dict(transfer=grid(results,'held',14),retention=grid(results,'probe',6))

def diagnostics(batch):
    assert 0<=batch['max_error']<=.002 and math.isfinite(batch['norm'])
    assert 0<=batch['argmax_flips']<=batch['offsets']<=batch['decisions']<=16*50
    scores=batch['returns']
    assert len(scores)==16 and all(0<=r<=1 for r in scores)
    groups=sum(len(set(scores[i:i+4]))>1 for i in range(0,16,4))
    assert groups==batch['active'] and (groups>0 or batch['norm']==0)
    assert abs(sum(scores)/16-batch['avg'])<1e-5
    return [groups,batch['decisions'],batch['offsets'],batch['argmax_flips'],
            round(batch['norm'],7),batch['max_error'],round(batch['avg'],7),
            sum(r>0 for r in scores),sum(r>=.999999 for r in scores),
            int(batch['axis']),batch['tokens'],batch['allocated']]

def collect():
    assert Path('guard.exit').read_text().strip()=='0'
    st,cut=[int(Path(p).read_text()) for p in ('start','deadline')]
    assert cut-st==82800
    timeseries=history(Path('resources.jsonl'))
    end=timeseries[-1]
    assert all(v==0 for v in end['exit'].values()) and st<end['at']<cut
    assert max(z['bytes'] for z in timeseries)<39_000_000_000
    data=json.loads(Path('cohort.json').read_text())
    paths=[p for d in data for k in ('fit','probe','held') for p in d[k]]
    assert len(data)==6 and len(paths)==len(set(paths))==len({p.split('/')[0] for p in paths})==264
    assert all([len(d[k]) for k in ('fit','probe','held')]==[24,6,14] for d in data)
    ids=[f'{f}/probe/{i}' if i<6 else f'{f}/held/{i-6}' for i in range(20) for f in range(6)]
    baseline={**pack('base5',ids[:60]),**pack('base7',ids[60:])}
    base_lengths={r['id']:r['steps'] for f in ('base5.json','base7.json') for r in read(f)['rows']}
    attrs=dict(families=[d['family'] for d in data],before=endpoint(baseline),
               elapsed_s=round(end['at']-st,1),disk_peak_sampled=max(z['bytes'] for z in timeseries),
               columns='active decisions offsets flips grad_norm logp_error credit positive full axis tokens peak_bytes'.split(),
               arms={})
    for slot,pair in [('5','AR'),('7','SH')]:
        assert (root/(slot+'.done')).is_file()
        log=Path(f'worker{slot}.log').read_text()
        for arm in pair:
            assert st<float((root/(arm+'.done')).read_text())<cut
            batches=history(root/(arm+'.jsonl'))
            assert all(b['arm']==arm and st<=b['at']<cut for b in batches)
            index={(b['stage'],b['batch']):b for b in batches}
            assert set(index)=={(i,j) for i in range(12) for j in range(3)}
            profile=[diagnostics(index[k]) for k in sorted(index)]
            if arm=='A':assert all(r[2]==0 for r in profile)
            assert all(prev[10]<nxt[10] for prev,nxt in zip(profile,profile[1:]))
            score=endpoint(pack(arm+'.final',ids))
            score['changed_lengths']=sum(r['steps']!=base_lengths[r['id']] for r in read(arm+'.final.json')['rows'])
            score['after_stage']=[]
            score['stage_s']=[]
            for i in range(12):
                group=[f'{i%6}/probe/{j}' for j in range(6)]
                values=pack(f'{arm}.block{i:02}',group)
                score['after_stage'].append(''.join(str(values[x]) for x in group))
                commits=re.findall(r' stage '+arm+' '+str(i)+r' ([\d.]+)',log)
                assert commits
                score['stage_s'].append(float(commits[-1]))
            score.update(train=profile,recorded_attempts=len(batches),
                         decisions_including_retries=sum(b['decisions'] for b in batches),
                         final_audit_s=round(read(arm+'.final.json')['seconds'],1))
            if 'placements' in batches[0]:
                counts=[index[k]['placements'] for k in sorted(index)]
                assert all(0<=n<=32 for n in counts)
                score['placements']=counts
            attrs['arms'][arm]=score
    return attrs
if __name__=='__main__': print(json.dumps(collect(),allow_nan=False,separators=(',',':')))
