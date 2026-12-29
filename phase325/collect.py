"""Aggregate only after both streams have exited cleanly. Discard action content and private labels."""
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
import json
from common import OUT,load
from replay import freeze,tasks,identify
from practice import subsets

def gather():
    assert load(Path('guard.exit'))==0
    start=load(Path('start'))
    assert load(Path('deadline'))-start==28800
    usage=[json.loads(t) for t in Path('resources.jsonl').read_text().splitlines()]
    assert start<=usage[0]['at']<=usage[-1]['at']<start+28800
    assert usage[-1]['exit']=={'5':0,'7':0}
    peak=max(r['bytes'] for r in usage)
    assert peak<5000000000
    gpu=[]
    for s in '57':
        for unit in (0,1):
            assert load(OUT/f'{s}.{unit}.done')['ok']==1
            gpu.append(load(OUT/f'{s}.{unit}.sample.ok')['sampled_peak_mib'])
    tok=Tokenizer.from_file('model/tokenizer.json')
    split=load(Path('sets.json'))
    meta=load(Path('split.info'))
    assert meta['parents']==22 and sum(meta['per_task'])==22
    seen={}
    ordinary=[]
    layout={}
    for j,items in enumerate(split):
        for i,p in enumerate(items):
            room=p.split('/')[0].split('-')[-1]
            layout[4*j+i]=seen.setdefault(room,len(seen))
        for s in subsets(split,j):
            b=load(OUT/f'{j}.{s}.orig')
            z=b['stats']
            assert len(b['rows'])==z['eligible'] and z['decisions']==z['eligible']+z['unaligned']+z['fallback']
            ordinary.append(dict(stage=j,**{key:z[key] for key in ('tokens','decisions','eligible','unaligned','fallback','tries')}))
    assert len(seen)==meta['layouts'] and len(ordinary)==11
    cases,evidence=freeze(tok)
    ranked={tuple(row['key']):row for r in evidence[2:] for row in r['ranking']}
    assert set(ranked)=={tuple(identify(c)) for c in cases}
    locked=max((OUT/f'{s}.rank').stat().st_mtime for s in (0,1))
    cost=Counter()
    rows=[]
    used=set()
    for h in (0,1):
        for side in (0,1):
            jobs=tasks(cases,side,h)
            for off in range(0,len(jobs),8):
                p=OUT/f'{h}.{side}.{off}.follow'
                assert p.stat().st_mtime>=locked-1.
                data=load(p)
                cost['follow_steps']+=data['steps']
                for (c,k),r in zip(jobs[off:off+8],data['rows'],strict=True):
                    key=(r['scene'],r['rank'])
                    assert key==tuple(identify(c)) and k==r['cmd']
                    assert (key,k,h) not in used
                    assert r['o']==ranked[key]['available'][k]
                    assert 0<=r['usable']<=3 and len(r['gain'])==3 and all(0<=v<=1 for v in r['gain'])
                    assert all(v==0 for v in r['gain'][r['usable']:])
                    assert r['tokens']<=640*r['calls'] and 0<=r['calls']<=6
                    used.add((key,k,h))
                    rows.append(dict(r,h=h))
                    cost.update(paths=1,follow_tokens=r['tokens'],follow_calls=r['calls'])
    assert len(rows)==4*len(ranked)<=896
    cost.update(first_steps=sum(r['steps'] for r in evidence),
                main_tokens=sum(z['tokens'] for z in ordinary),
                alternate_tokens=sum(z['pool'].get('tokens',0) for z in evidence))
    return dict(data=meta,layout=layout,ordinary=ordinary,history=evidence,follow=rows,
                cost=dict(cost,seconds=usage[-1]['at']-start,peak_mib=gpu,bytes=peak))

if __name__=='__main__':print(json.dumps(gather(),allow_nan=False,separators=(',',':')))
