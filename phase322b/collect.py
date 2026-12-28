"""Check paired schedules against the prior, then aggregate locally anonymous numbers."""
from collections import defaultdict,Counter
from pathlib import Path
from random import Random
import json
from oldcollect import OUT,get,audit,tails
from scope import stratify,NAMES

def gather():
    cost=audit()
    cost['reset_checks_env_steps']=6
    left=tails(cost)
    draw=get('sets.json')
    roomid=lambda x:int(x.split('/')[0].split('-')[-1])
    rooms=sorted({roomid(p) for seq in draw.values() for a in seq for p in a})
    rng=Random(32263)
    rng.shuffle(rooms)
    prior_areas={roomid(p) for k in 'AB' for g in get('original.json')[k] for p in g}
    groups=[]
    action_ids={}
    for j in range(1,6):
        rows=get(OUT/f'{j}.0.coded')
        assert rows==get(OUT/f'{j}.1.coded')
        locked=get(OUT/f'{j}.0.prior')
        assert locked==get(OUT/f'{j}.1.prior')
        for r,lock in zip(rows,locked,strict=True):
            cmds=lock.pop('commands')
            assert r==dict(lock,o=r['o']) and len(cmds)==len(set(cmds))==len(r['o'])==r['count']
            assert r['policy']['U']==0 and set(r['policy'])==set(NAMES)
            assert set(r['policy'].values())==set(range(len(cmds)))
            assert set(r['o'])<={0,1} and r['group'][0]==cmds[0].split()[0]
            assert r['group'][1]==r['cell']//2 and r['stage']==j
            if j==1:assert r['policy']['K']==r['policy']['S']
        n=0
        for role in 'AB':
            for i,src in enumerate(draw[role][j]):
                scene=4*(j if role=='A' else j-2)+i
                zone=[r for r in rows if r['scene']==scene and r['role']==role]
                chosen=stratify(zone,scene) if role=='B' else []
                hist=Counter()
                sample=[]
                for k,r in enumerate(zone):
                    assert k==r['idx'] and r['room']==roomid(src)
                    assert r['sample']==(chosen.index(k) if k in chosen else -1)
                    ids=tuple(r['policy'][x] for x in NAMES)
                    code=action_ids.setdefault(r['group'][0],len(action_ids))
                    desc=(ids,tuple(r['o']),r['cell'],code,tuple(r['margin'][x] for x in 'ESKL'),
                          tuple(r['verdict'][x] for x in 'ESKL'),r['recent'],r['top'],r['zero'])
                    hist[desc]+=1
                    if k not in chosen:continue
                    streams=[]
                    for h in range(2):
                        current=[]
                        for pos in range(len(r['o'])):
                            a=left.pop((scene,k,pos,h))
                            assert a['rank']==r['sample'] and a['o']==r['o'][pos]
                            current.append([a['usable'],*[round(x,12) for x in a['gain']]])
                        streams.append(current)
                    sample.append([desc,streams])
                rng.shuffle(sample)
                groups.append(dict(scene=scene,layout=rooms.index(roomid(src)),fresh=roomid(src) not in prior_areas,
                                   role=role,family=j,n=len(zone),hist=sorted(hist.items()),sampled=sample))
                n+=len(zone)
        assert n==len(rows)
    assert not left and len(groups)==36
    return dict(order=NAMES,cost=cost,split=get('split.info'),groups=groups)
if __name__=='__main__':print(json.dumps(gather(),allow_nan=False,separators=(',',':')))
