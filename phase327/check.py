"""Independent no-advice action generation. Evaluate realized progress including the free first action."""
from pathlib import Path
import os
from common import OUT,save,load,stamp
from template import pick,render
from select_action import apply
from bank import batches,pairs_from
from decisions import work

def restore_histories(sim,spec,cases):
    assert 1<=len(cases)<=8
    states=[dict(full=[],act=[],state=c['state'],live=True) for c in cases]
    observed=sim.send('start',[c['source'] for c in cases],audit=False)
    moves=0
    for t in range(max(len(c['history']) for c in cases)+1):
        actions=[None]*len(states)
        for i,(c,s) in enumerate(zip(cases,states,strict=True)):
            n=len(c['history'])
            if t>n:continue
            text,menu=observed[i]
            s['full'].append(text)
            s['menu']=sorted(menu)
            if not t:s['goal']=text.rsplit('Your task is to:',1)[1].strip()
            assert tuple(s['menu'])==c['menus'][t]
            assert render(spec,s['full'],s['act'],s['goal'],s['menu'])==c['prompts'][t]
            if t<n:
                actions[i]=c['history'][t]
                assert actions[i] in menu
                s['act'].append(actions[i])
                moves+=1
        if not any(actions):break
        after=sim.send('step',actions,audit=False)
        for i,a in enumerate(actions):
            if a is not None:
                observed[i],flag=after[i]
                assert flag is None and observed[i] is not None
    assert all(s['act']==list(c['history']) for s,c in zip(states,cases,strict=True))
    return states,moves

def choose(e,request,states,rows,t,h,fit):
    active=[i for i,s in enumerate(states) if s['live']]
    batch=[None]*len(states)
    for attempt in (0,1):
        todo=[i for i in active if batch[i] is None]
        if not todo:break
        prompts=[]
        params=[]
        for i in todo:
            s=states[i]
            prompts.append(s['prompt'] if fit else render(e.spec,s['full'],s['act'],s['goal'],s['menu']))
            seed=(32780000 if fit else 32760000)+h*3200+rows[i]['i']*8+t*2+attempt
            params.append(e.make(temperature=.85,top_p=1.,top_k=-1,max_tokens=640,seed=seed))
        reply=e.llm.generate(prompts,params,lora_request=request,use_tqdm=False)
        for i,x in zip(todo,reply,strict=True):
            y=x.outputs[0]
            assert len(x.prompt_token_ids)+640<=20480 and len(y.token_ids)<=640
            rows[i]['tokens']+=len(y.token_ids)
            rows[i]['calls']+=1
            batch[i],_=pick(y.text,states[i]['menu'])
    return batch

def probe(sim,e,request,jobs,h):
    cases=[c for i,c in jobs]
    states,moves=restore_histories(sim,e.spec,cases)
    rows=[dict(i=i,scene=c['rec']['scene'],tokens=0,calls=0,first=None,gain=[0.]*4,usable=4,ended=0) for i,c in jobs]
    for t in range(4):
        if not any(s['live'] for s in states):break
        actions=choose(e,request,states,rows,t,h,False)
        for i,(s,a) in enumerate(zip(states,actions,strict=True)):
            if not s['live']:continue
            if a is None:
                s['live']=False
                rows[i]['usable']=t
                continue
            assert a in s['menu']
            if not t:rows[i]['first']=a
            nxt=apply(s['state'],a)
            rows[i]['gain'][t]=nxt['value']-s['state']['value']
            s['act'].append(a)
            s['state']=nxt
            moves+=1
        if not any(actions):break
        after=sim.send('step',actions,audit=False)
        for i,s in enumerate(states):
            if not s['live']:continue
            result,flag=after[i]
            assert flag is None
            if result is None:
                s['live']=False
                rows[i]['ended']=1
            else:
                s['full'].append(result[0])
                s['menu']=sorted(result[1])
    return dict(steps=moves,rows=rows)

def fit_recall(e,request,jobs,h):
    rows=[dict(i=i,scene=p['scene'],tokens=0,calls=0) for i,(c,p) in jobs]
    states=[dict(live=True,prompt=c['prompts'][-1],menu=c['menus'][-1]) for i,(c,p) in jobs]
    answers=choose(e,request,states,rows,0,h,True)
    for r,answer,(i,(c,p)) in zip(rows,answers,jobs,strict=True):
        good=p['prefer']
        r['kind']=0 if answer is None else 1 if answer==c['commands'][good] else 2 if answer==c['commands'][1-good] else 3
    return dict(rows=rows,steps=0)

def order(h):
    return (0,1,2,3) if h%2==0 else (3,2,1,0)

def main():
    from actor import Engine
    from bridge import Simulator
    from tokenizers import Tokenizer
    from vllm.lora.request import LoRARequest
    slot=os.environ['SLOT']
    side='57'.index(slot)
    assert (OUT/'trained.ok').exists() and all((OUT/f'{s}.c.ok').exists() for s in '57')
    tok=Tokenizer.from_file('model/tokenizer.json')
    teaching=pairs_from(batches(False,tok)[0],load(OUT/'results'))
    test=batches(True,tok)[0]
    assert 0<len(test)<=80
    e=Engine(slot,1)
    requests=[e.current]+[LoRARequest('point'+str(a),20+a,str((OUT/f'point{a}').resolve())) for a in range(1,4)]
    sim=Simulator()
    try:
        for fit,inputs,flows in [(False,test,2),(True,teaching,4)]:
            for h in range(flows):
                selected=work(len(inputs),side,h)
                for a in order(h):
                    for off in range(0,len(selected),8):
                        path=OUT/f'{int(fit)}.{side}.{h}.{a}.{off}.read'
                        jobs=[(i,inputs[i]) for i in selected[off:off+8]]
                        if not path.exists():
                            data=fit_recall(e,requests[a],jobs,h) if fit else probe(sim,e,requests[a],jobs,h)
                            save(path,data)
                        assert [r['i'] for r in load(path)['rows']]==[i for i,c in jobs]
                    stamp('observed',int(fit),h,a,len(selected))
    finally:sim.close()

if __name__=='__main__':main()
