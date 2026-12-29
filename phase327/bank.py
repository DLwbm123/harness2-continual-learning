"""Make the same observed history and actual reply available to all methods."""
from pathlib import Path
from collections import Counter
from random import Random
import time
from common import OUT,load,save
from decisions import decision,describe,schedule
from observations import parse
from select_action import initial,apply
from split import room

def ready(paths):
    cutoff=int(Path('deadline').read_text())-180
    while not all(p.exists() for p in paths):
        if time.time()>=cutoff:raise TimeoutError('barrier')
        time.sleep(3.)

def lock(path,value):
    if path.exists():assert load(path)==value
    else:save(path,value)

def split(probe):
    items=load(Path('probe.json' if probe else 'train.json'))
    assert len(items)==(20 if probe else 12)
    return items

def prefix(probe,b):
    return str(int(probe))+'.'+str(b)

def sampled(probe,b,rows,items,tok):
    """Deduplicate before any new fork. Stop at the first incomplete history."""
    parsed={}
    for r in rows:
        p=parse(r,tok)
        assert not p['hint'] and (r['i'],r['t']) not in parsed
        parsed[r['i'],r['t']]=(r,p)
    cases=[]
    sizes=[]
    for q in (0,1):
        scene=2*b+q
        seen=set()
        pool=[]
        for i in range(4*q,4*q+4):
            history=[]
            menus=[]
            prompts=[]
            for t in range(13):
                if (i,t) not in parsed:break
                u,z=parsed[i,t]
                if t==0:state=initial(z['words'])
                assert state['words']==z['words']
                h=tuple(history)
                menus.append(z['menu'])
                prompts.append(tok.decode(u['ids'][:u['start']],skip_special_tokens=False))
                if h not in seen and len(z['menu'])>=2:
                    meta=dict(role='A',scene=scene,idx=len(pool),turn=t,stage=items[q]['stage'],actor=i)
                    pool.append(dict(state=state,source=items[q]['source'],menus=tuple(menus),history=h,
                                commands=(z['act'],),prompts=tuple(prompts),original=u,rec=meta))
                seen.add(h)
                nxt=apply(state,z['act'])
                assert abs(nxt['value']-state['value']-u['gain'])<1.e-7
                state=nxt
                history.append(z['act'])
        sizes.append(len(pool))
        chosen=Random(32720000+int(probe)*100+scene).sample(range(len(pool)),min(4 if probe else 16,len(pool)))
        for idx,k in enumerate(sorted(chosen)):
            case=pool[k]
            case['rec']['sample']=idx
            cases.append(case)
    return cases,dict(totals=sizes,draw=[c['rec'] for c in cases])

def batches(probe,tok):
    data=split(probe)
    costs=Counter()
    bank=[]
    rows=[]
    for b in range(len(data)//2):
        base=prefix(probe,b)
        raw=load(OUT/(base+'.orig'))
        assert raw['b']==b and bool(raw['probe'])==probe
        rows.extend(raw['rows'])
        assert len(raw['rows'])==raw['stats']['eligible']
        for k in ('tokens','eligible','decisions','nonzero','tries','fallback','unaligned'):
            costs[k]+=raw['stats'][k]
        group,saved=sampled(probe,b,raw['rows'],data[2*b:2*b+2],tok)
        assert saved==load(OUT/(base+'.pool'))
        costs.update(pool=sum(saved['totals']),sampled=len(group))
        if probe:
            bank+=group
            continue
        alt=[]
        for k in range(0,len(group),8):alt.extend(load(OUT/(base+'.'+str(k)+'.alt')))
        for c,r in zip(group,alt,strict=True):
            costs.update(alt_tokens=r['tokens'],alt_tries=r['tries'],same=r['same'],illegal=r['illegal'],
                         misaligned=r['unaligned'])
            ok=r['alt'] is not None
            assert r['tries']==int(ok)+r['same']+r['illegal']+r['unaligned']
            if not ok:
                assert r['tries']==2 and r['reply'] is None
                continue
            y=r['reply']
            u=c['original']
            assert y['ids'][:y['start']]==u['ids'][:u['start']]
            assert tok.decode(y['ids'][y['start']+y['first']:],skip_special_tokens=False).strip()==r['alt']
            assert r['alt'] in c['menus'][-1] and c['commands'][0]!=r['alt']
            c.update(commands=(c['commands'][0],r['alt']),alt=y)
            bank.append(c)
    assert len(bank)==len({(c['rec']['scene'],c['rec']['sample']) for c in bank})
    assert len(rows)==costs['eligible']==costs['decisions']-costs['unaligned']-costs['fallback']
    if not probe:assert costs['alt_tries']==len(bank)+costs['same']+costs['illegal']+costs['misaligned']
    return bank,rows,dict(costs,kept=len(bank))

def evidence(bank):
    pairs={}
    cost=Counter()
    for side in (0,1):
        for h in (0,1):
            jobs=schedule(len(bank),side,h)
            for off in range(0,len(jobs),8):
                saved=load(OUT/f'{side}.{h}.{off}.follow')
                cost['steps']+=saved['steps']
                for (i,a),r in zip(jobs[off:off+8],saved['rows'],strict=True):
                    c=bank[i]
                    rec=c['rec']
                    assert (r['scene'],r['idx'],r['rank'],r['cmd'])==(rec['scene'],rec['idx'],rec['sample'],a)
                    assert (i,h,a) not in pairs and abs(apply(c['state'],c['commands'][a])['value']-c['state']['value']-r['first'])<1e-8
                    pairs[i,h,a]=r
                    cost.update(tokens=r['tokens'],calls=r['calls'],paths=1)
    assert len(pairs)==4*len(bank)
    layouts={}
    result=[]
    for i,c in enumerate(bank):
        meta=c['rec']
        group=[pairs[i,h,k] for h in (0,1) for k in (0,1)]
        layout=layouts.setdefault(room(c['source']),len(layouts))
        detail=[{k:r[k] for k in ('cmd','first','gain','usable','ended')} for r in group]
        result.append(dict(i=i,scene=meta['scene'],turn=meta['turn'],rank=meta['sample'],
                           room=layout,paths=detail,**decision(group)))
    return dict(examples=result,cost=dict(cost),gate=describe(result))

def pairs_from(bank,raw):
    assert raw['gate']==describe(raw['examples']) and raw['gate']['admitted']
    return [(bank[p['i']],p) for p in raw['examples'] if p['w']>0]

def pack(c,p,tok,full):
    a=p['prefer']
    assert a in (0,1) and p['w']>0
    if full:
        m,n=c['original'],c['alt']
        prefix=m['ids'][:m['start']]
        assert n['ids'][:n['start']]==prefix
        tails=[v['ids'][v['start']:] for v in (m,n)]
    else:
        text=c['prompts'][-1]+'Action:'
        prefix=tok.encode(text,add_special_tokens=False).ids
        tails=[]
        for command in c['commands']:
            s=text+' '+command
            v=tok.encode(s,add_special_tokens=False).ids
            assert tok.decode(v,skip_special_tokens=False)==s and v[:len(prefix)]==prefix
            tails.append(v[len(prefix):])
    assert tails[0]!=tails[1] and all(v and len(prefix)+len(v)<=6144 for v in tails)
    same=0
    for x,y in zip(*tails):
        if x!=y:break
        same+=1
    # A complete command may be a prefix of the other. An empty side adds zero after cancellation.
    return dict(i=p['i'],scene=p['scene'],w=p['w'],start=len(prefix)+same,
                ids=[prefix+tails[a],prefix+tails[1-a]],lengths=[len(t)-same for t in tails],common=same)
