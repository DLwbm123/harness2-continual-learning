"""Verify the private manifests, release only anonymous counts and numerical contrasts."""
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction
from random import Random
import json

OUT=Path('output')
NAMES=('U','E','S','K','PE','PS','PK')
def get(p):return json.loads(Path(p).read_text())

def audit():
    events=[json.loads(line) for line in Path('resources.jsonl').read_text().splitlines()]
    first=get('start')
    assert get('deadline')==first+28800 and first<=events[0]['at']<=events[-1]['at']<first+28800
    assert get('guard.exit')==0 and events[-1]['exit']=={'5':0,'7':0}
    assert all(get(OUT/f'{slot}.{part}.done')['ok']==1 for part in (0,1) for slot in '57')
    peak=max(row['bytes'] for row in events)
    assert peak<5000000000
    peaks=[[get(OUT/f'{slot}.{part}.sample.ok')['sampled_peak_mib'] for slot in '57'] for part in (0,1)]
    cost=dict(seconds=round(events[-1]['at']-first,1),disk_bytes=peak,peak_mib=peaks)
    stats=Counter()
    for p in OUT.glob('*.orig'):
        o=get(p)
        stats['batches']+=1
        for k in ('decisions','tokens','tries','unaligned','fallback','eligible'):stats[k]+=o['stats'][k]
    assert stats['batches']==20
    cost['actor']=dict(stats)
    cost['replay_steps']=sum(get(p)['steps'] for p in OUT.glob('*.one'))
    return cost

def tails(cost):
    result={}
    counts=Counter()
    for stream in range(2):
        for side in range(2):
            expected=get(OUT/f'{stream}.{side}.donepaths')['n']
            got=0
            for off in range(0,expected,8):
                chunk=get(OUT/f'{stream}.{side}.{off}.tail')
                counts['env_steps']+=chunk['steps']
                for z in chunk['rows']:
                    k=z['scene'],z['idx'],z['cmd'],stream
                    assert k not in result
                    assert (z['scene']+z['rank']+z['cmd']+stream)%2==side
                    assert len(z['gain'])==3 and min(z['gain'])>=0 and sum(z['gain'])<=1+1.e-8
                    assert z['usable'] in range(4) and 0<=z['tokens']<=640*z['calls']<=3840
                    assert sum(z['gain'][z['usable']:])==0.
                    result[k]=z
                    got+=1
                    for field in ('calls','tokens','ended'):counts[field]+=z[field]
                    counts['paths']+=1
                    counts['truncated']+=int(z['usable']<3)
            assert expected==got
    cost['tails']=dict(counts)
    return result

def check_scope(rows,history):
    grouped=defaultdict(list)
    for r in rows:
        for arm in 'ESK':
            key=(arm,r['cell'])
            data=history[key]
            sign=1 if sum(data)>0 and sum(x>0 for x in data)>=2 else (
                -1 if sum(data)<0 and sum(x<0 for x in data)>=2 else 0)
            assert r['verdict'][arm]==sign
            a=r['policy'][arm]
            assert r['policy']['P'+arm]==(a if sign>0 else 0)
            if r['role']=='A' and a:grouped[key,r['scene']].append(r['o'][a]-r['o'][0])
    for (key,_),v in grouped.items():history[key].append(Fraction(sum(v),len(v)))

def gather():
    cost=audit()
    remaining=tails(cost)
    h=defaultdict(list)
    public=[]
    mappings=get('sets.json')
    layouts=sorted({int(x.split('/')[0].split('-')[-1]) for role in 'AB'
                    for group in mappings[role] for x in group})
    Random(32244).shuffle(layouts)
    rng=Random(32246)
    for j in range(1,6):
        rows=get(OUT/f'{j}.0.coded')
        assert rows==get(OUT/f'{j}.1.coded')
        prior=get(OUT/f'{j}.0.prior')
        assert prior==get(OUT/f'{j}.1.prior')
        for r,lock in zip(rows,prior,strict=True):
            cmds=lock.pop('commands')
            assert r==dict(lock,o=r['o']) and r['count']==len(set(cmds))==len(cmds)==len(r['o'])
            assert r['stage']==j and r['policy']['U']==0
            assert set(r['policy'].values())==set(range(len(cmds))) and set(r['policy'])==set(NAMES)
            assert set(r['o'])<={0,1} and r['role'] in ('A','B')
            if j==1:assert r['role']=='A' and r['policy']['K']==r['policy']['S']
        check_scope(rows,h)
        used=0
        for role in 'AB':
            for i,name in enumerate(mappings[role][j]):
                scene=4*(j if role=='A' else j-2)+i
                lid=layouts.index(int(name.split('/')[0].split('-')[-1]))
                zone=[r for r in rows if r['scene']==scene and r['role']==role]
                chosen=sorted(Random(32242+scene).sample(range(len(zone)),min(8,len(zone)))) if role=='B' else []
                count=Counter()
                sampled=[]
                for k,r in enumerate(zone):
                    assert r['idx']==k and r['sample']==(chosen.index(k) if k in chosen else -1)
                    assert 0<=r['cell']<4 and r['recent'] in (0,1)
                    ids=tuple(r['policy'][x] for x in NAMES)
                    desc=(r['cell'],r['recent'],ids,tuple(r['o']),tuple(r['verdict'][x] for x in 'ESK'))
                    count[desc]+=1
                    if k not in chosen:continue
                    samples=[]
                    for stream in range(2):
                        a=[]
                        for cmd in range(r['count']):
                            z=remaining.pop((scene,k,cmd,stream))
                            assert z['rank']==r['sample'] and z['o']==r['o'][cmd]
                            a.append([z['usable'],*[round(x,12) for x in z['gain']]])
                        samples.append(a)
                    sampled.append([desc,samples])
                rng.shuffle(sampled)
                public.append(dict(role=role,family=j,scene=scene,layout=lid,n=len(zone),
                                   hist=sorted(count.items()),sampled=sampled))
                used+=len(zone)
        assert used==len(rows)
    assert not remaining and len(public)==36
    return dict(cost=cost,split=get('split.info'),order=NAMES,groups=public)

if __name__=='__main__':print(json.dumps(gather(),allow_nan=False,separators=(',',':')))
