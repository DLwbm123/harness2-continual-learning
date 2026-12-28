"""Validate immutable locks, training, cost and evaluation. Export no text, paths or weights."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean
from math import isfinite,fsum
import json,os
from common import OUT,load
from rules import ARMS,STREAMS,NAMES,label,order,schedule,decision,summarize,draw

def stamp(path):
    z=load(path)
    assert z['elapsed']>=0 and z['sampled_peak_mib']>=0
    return z

def training(arm,j,ledger):
    k=f'{arm}.{j}'
    def item(ext):return load(OUT/(k+'.'+ext))
    sample=item('sample')
    rows=item('rows')
    base=sample['stats']
    assert j==sample['family']==sample['stage']
    assert len(rows)==base['eligible']==base['decisions']-base['fallback']-base['unaligned']
    assert 0<len(rows)<=128
    live=sum(abs(r['adv'])>1.e-7 for r in rows)
    assert live==base['nonzero']
    plan=item('prior')
    inds=draw(plan['records'],j)
    assert plan['draw']==inds and len(inds)<=32
    actual=item('review')
    assert actual['candidates']==len(plan['records']) and actual['stage']==j
    observed=actual['feedback']
    assert actual['stats']==summarize(arm,observed)
    updates=[]
    pairlist=[]
    for i,r in zip(inds,observed,strict=True):
        p=plan['records'][i].copy()
        actions=p.pop('commands')
        assert len(set(actions))==len(actions)==r['count']==len(r['o'])
        assert r==dict(p,o=r['o']) and r['role']=='A' and r['stage']==j
        assert set(r['o'])<={0,1} and set(p['policy'].values())==set(range(len(actions)))
        for x in 'SK':
            g=x,tuple(r['cell_key'])
            hist=ledger[g]
            prediction=r['margin'][x]
            adj=prediction+fsum(mean(a) for a in hist.values())/(1+len(hist))
            assert r['verdict'][x]==int(adj>1.e-12)-int(adj< -1.e-12)
            idx=p['policy'][x]
            if idx:updates.append((g,r['room'],r['o'][idx]-r['o'][0]-prediction))
        if decision(arm,r)['reason']=='taught':pairlist.append((r['scene'],r['idx']))
    for g,room,v in updates:ledger[g][room].append(v)
    pairs=item('pairs')
    assert [(p['scene'],p['idx']) for p in pairs]==pairlist and len(set(pairlist))==len(pairs)
    assert all(z['cmd'][0]!=z['cmd'][1] and len(z['cmd'])==2 for z in pairs)
    learn=item('update')
    assert learn['family']==learn['stage']==j
    assert learn['active']==live and learn['update']==bool(live)
    assert learn['error_mean']<=.15 and learn['error_max']<=1.5
    assert learn['selected']==len(pairs) and learn['used']==(len(pairs) if live else 0)
    if live:
        assert learn['response']['mean_kl']<=.02 and learn['change_norm']>0
        assert learn['changed_tensors']>0 and learn['halvings']<=4
        assert learn['aux']['rl_norm']>0
        assert bool(learn['aux']['pair_norm'])==bool(pairs)
    if j:
        assert (OUT/('entry0.1' if j==1 else 'entry'+k)/'state.pt').is_file()
        if any(r['t']==0 for r in rows):assert learn['carry'] is not None
    assert (OUT/f'entry{arm}.{j+1}'/'adapter_model.safetensors').is_file()
    costs={n:stamp(OUT/(k+'.'+n+'.ok')) for n in ('sample','review','update')}
    return dict(arm=NAMES[arm],stage=j,shared=not j,
                actor={t:base[t] for t in ('decisions','tries','tokens','eligible','nonzero','fallback',
                                         'unaligned','proxy_sum','proxy_full','offered','took','active_tokens')},
                shadow_tokens=sample.get('shadow',{}).get('tokens',0),candidates=actual['candidates'],
                replay_steps=actual['steps'],selected_commands=sum(r['count'] for r in observed),
                stats=actual['stats'],learn=learn,resources=costs)

def gather():
    start=load(Path('start'))
    assert load(Path('guard.exit'))==0 and load(Path('deadline'))==start+82800
    usage=[json.loads(a) for a in Path('resources.jsonl').read_text().splitlines()]
    peak=max(r['bytes'] for r in usage)
    assert 0<peak<15000000000 and start<=usage[0]['at']<=usage[-1]['at']<start+82800
    assert all(load(OUT/f'{slot}.1.done')['ok']==1 for slot in '57')
    end_fit=max(load(OUT/(s+'.trained'))['at'] for s in ARMS)
    train=[]
    for arm in ARMS:
        history=defaultdict(lambda:defaultdict(list))
        for j in range(0 if arm=='0' else 1,6):
            train.append(training(arm,j,history))
    assert len(train)==21
    records={}
    scored=[]
    for slot in '57':
        for arm,at,stream in schedule(slot):
            key=label(arm,at,stream)
            z=stamp(OUT/(key+'.score.ok'))
            n=8 if at==2 else 24
            rows=[]
            for i in range(0,n,8):
                path=OUT/f'{key}.{i}.audit'
                assert path.stat().st_mtime>=end_fit-1.
                block=load(path)['rows']
                assert [r['id'] for r in block]==list(range(i,i+8))
                for r in block:
                    assert r['win'] in (0,1) and 1<=r['steps']<=50
                    assert 0<=r['fallback']<=r['steps']<=r['tries']<=5*r['steps']
                    assert ('exposed' in r)==(arm=='4')
                    if arm=='4':assert r['exposed'] in (0,1)
                rows.extend(block)
            run=NAMES[arm]+str(at)
            h=STREAMS.index(stream)
            assert (run,h) not in records
            records[run,h]=rows
            scored.append(dict(name=run,h=h,rows=rows,resources=z))
    assert len(records)==18 and sum(map(len,records.values()))==304
    dev=load(Path('dev.json'))
    rooms={}
    layout=[rooms.setdefault(dev[j][q].split('/')[0].split('-')[-1],len(rooms)) for j,q in order()]
    return dict(training=train,scored=scored,layout=layout,family=[j for j,q in order()],
                cost=dict(bytes=peak,seconds=round(usage[-1]['at']-start,1),train_seconds=round(end_fit-start,1)))

if __name__=='__main__':print(json.dumps(gather(),allow_nan=False,separators=(',',':')))
