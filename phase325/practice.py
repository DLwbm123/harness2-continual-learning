"""Collect the actor's original and alternative complete responses. No feedback during selection."""
from pathlib import Path
from random import Random
import time
import actor
from common import load,save,stamp,OUT
from observations import parse
from decide import nominate
from template import pick
from weighting import capture

def lock(path,data):
    if path.exists():assert load(path)==data
    else:save(path,data)

def wait(path):
    while not path.exists():
        if time.time()>=int(Path('deadline').read_text())-180:raise TimeoutError('peer stalled')
        time.sleep(2.)
    return load(path)

def subsets(split,j):
    assert len(split[j])==(2 if j==4 else 4)
    return range(len(split[j])//2)

class Plain:
    def __init__(self,j):self.stage=j
    def choose(self,menu,history,state,original,seed):
        return (original,),dict(U=0),0,{},0

def selected(rows,ids,tok,j,side):
    cases=nominate(Plain(j),rows,ids,tok,'A',j,side)
    result=[]
    for q in range(2):
        scene=4*j+side*2+q
        unit=[c for c in cases if c['rec']['scene']==scene]
        indices=sorted(Random(32510000+scene).sample(range(len(unit)),min(len(unit),16)))
        for rank,i in enumerate(indices):
            case=unit[i]
            rec=case['rec']
            rec['sample']=rank
            t=rec['turn']
            # Earliest aligned occurrence is the same one used by the history de-duplicator.
            found=[r for r in rows if r['t']==t and r['i']//4==q
                and tok.decode(r['ids'][:r['start']],skip_special_tokens=False)==case['prompts'][-1]
                and parse(r,tok)['act']==case['commands'][0]]
            assert found
            rec['actor_id']=min(r['i'] for r in found)
            result.append(case)
    return result,len(cases)

def proposal(e,cases):
    result=[dict(tokens=0,tries=0,illegal=0,unaligned=0,same=0,alt=None,reply=None) for _ in cases]
    for attempt in (0,1):
        todo=[i for i,r in enumerate(result) if r['reply'] is None]
        if not todo:break
        prompts=[cases[i]['prompts'][-1] for i in todo]
        seeds=[32520000+(cases[i]['rec']['scene']*16+cases[i]['rec']['sample'])*2+attempt for i in todo]
        params=[e.make(temperature=.85,top_p=1.,top_k=-1,seed=seed,max_tokens=640,logprobs=8) for seed in seeds]
        responses=e.llm.generate(prompts,params,lora_request=e.current,use_tqdm=False)
        for i,v in zip(todo,responses,strict=True):
            row=result[i]
            c=cases[i]
            o=v.outputs[0]
            row['tokens']+=len(o.token_ids)
            row['tries']+=1
            assert len(o.token_ids)<=640 and len(v.prompt_token_ids)+640<=20480
            menu=c['menus'][-1]
            cmd,_=pick(o.text,menu)
            if cmd is None:row['illegal']+=1;continue
            assert cmd in menu
            if cmd==c['commands'][0]:row['same']+=1;continue
            packed=capture(e.tok,v.prompt_token_ids,o,cmd,menu)
            if packed is None:row['unaligned']+=1;continue
            assert e.tok.decode(packed['ids'][:packed['start']],skip_special_tokens=False)==c['prompts'][-1]
            row.update(alt=cmd,reply=packed)
    return result

def collect(side,e,sim,tok):
    split=load(Path('sets.json'))
    for j in range(6):
        if side not in subsets(split,j):continue
        ids=split[j][side*2:side*2+2]
        path=OUT/f'{j}.{side}.orig'
        if not path.exists():
            actor.get_scenes=lambda family:[p for p in ids for _ in range(4)]
            actor.seed=lambda family,i,t,a:32500000+(((j*2+side)*8+i)*16+t)*3+a
            rows,stats,_=actor.run(e,sim,j,0)
            save(path,dict(j=j,side=side,rows=rows,stats=stats))
        saved=load(path)
        assert saved['j']==j and saved['side']==side and len(saved['rows'])==saved['stats']['eligible']
        stamp('base',j,side,len(saved['rows']))
        if not j:continue
        cases,n=selected(saved['rows'],ids,tok,j,side)
        lock(OUT/f'{j}.{side}.pool',dict(all=n,draw=[c['rec'] for c in cases]))
        for offset in range(0,len(cases),8):
            target=OUT/f'{j}.{side}.{offset}.alt'
            if not target.exists():save(target,proposal(e,cases[offset:offset+8]))
            assert len(load(target))==len(cases[offset:offset+8])
            stamp('alternative',j,side,offset+len(load(target)),len(cases))

def reconstruct(split,j,side,tok):
    ids=split[j][side*2:side*2+2]
    raw=load(OUT/f'{j}.{side}.orig')
    assert (raw['j'],raw['side'])==(j,side)
    cases,n=selected(raw['rows'],ids,tok,j,side)
    assert load(OUT/f'{j}.{side}.pool')==dict(all=n,draw=[c['rec'] for c in cases])
    alternates=[]
    for offset in range(0,len(cases),8):alternates+=load(OUT/f'{j}.{side}.{offset}.alt')
    keep=[]
    for c,r in zip(cases,alternates,strict=True):
        ok=int(r['alt'] is not None)
        assert 1<=r['tries']<=2 and r['tries']==ok+r['same']+r['illegal']+r['unaligned']
        if not ok:
            assert r['reply'] is None and r['tries']==2
            continue
        z=r['reply']
        assert tok.decode(z['ids'][:z['start']],skip_special_tokens=False)==c['prompts'][-1]
        assert tok.decode(z['ids'][z['start']+z['first']:],skip_special_tokens=False).strip()==r['alt']
        assert r['alt']!=c['commands'][0] and r['alt'] in c['menus'][-1]
        c['commands']=(c['commands'][0],r['alt'])
        keep.append(c)
    return keep,alternates,n
