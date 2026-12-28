"""Reconstruct exact prompts. Branch on explicit legal commands. No generation on the first move."""
from select_action import apply,opportunity
from template import render,pick

def receive(s,obs):
    s['active']=obs is not None
    if s['active']:
        s['full'].append(obs[0])
        s['menu']=sorted(obs[1])
        assert s['menu']

def replay(sim,spec,jobs):
    assert 1<=len(jobs)<=8
    states=[dict(full=[],act=[],state=c['state']) for c,k in jobs]
    obs=sim.send('start',[c['source'] for c,k in jobs],audit=False)
    steps=0
    for t in range(max(len(c['history']) for c,k in jobs)+1):
        act=[None]*len(jobs)
        for i,((c,k),s) in enumerate(zip(jobs,states,strict=True)):
            h=c['history']
            if t>len(h):continue
            text,menu=obs[i]
            assert tuple(sorted(menu))==c['menus'][t]
            s['full'].append(text)
            if t==0:s['goal']=text.rsplit('Your task is to:',1)[1].strip()
            assert render(spec,s['full'],s['act'],s['goal'],sorted(menu))==c['prompts'][t]
            if t==len(h):
                act[i]=c['commands'][k]
                nxt=apply(s['state'],act[i])
                assert nxt['value']==s['state']['value']
                s['state']=nxt
            else:act[i]=h[t]
            assert act[i] in menu
            s['act'].append(act[i])
            steps+=1
        ans=sim.send('step',act,audit=False)
        for i,((c,k),s) in enumerate(zip(jobs,states,strict=True)):
            if act[i] is None:continue
            after,flag=ans[i]
            assert flag is None
            if t<len(c['history']):
                assert after is not None
                obs[i]=after
            else:receive(s,after)
    return states,steps

def one_step(sim,spec,cases):
    work=[(i,k) for i,c in enumerate(cases) for k in range(len(c['commands']))]
    out=[[None]*len(c['commands']) for c in cases]
    steps=0
    for n in range(0,len(work),8):
        group=work[n:n+8]
        states,used=replay(sim,spec,[(cases[i],k) for i,k in group])
        steps+=used
        for (i,k),s in zip(group,states,strict=True):
            out[i][k]=int(s['active'] and opportunity(s['state'],s['menu']))
    return out,steps

def follow(sim,e,jobs,stream):
    states,steps=replay(sim,e.spec,jobs)
    results=[]
    for i,(c,k) in enumerate(jobs):
        r=c['rec']
        assert r['role']=='B' and 0<=r['sample']<8
        s=states[i]
        results.append(dict(scene=r['scene'],idx=r['idx'],rank=r['sample'],cmd=k,
                            o=int(s['active'] and opportunity(s['state'],s['menu'])),
                            tokens=0,calls=0,gain=[0.]*3,usable=3,ended=int(not s['active'])))
    for t in range(3):
        active=[i for i,s in enumerate(states) if s['active']]
        if not active:break
        cmds=[None]*len(jobs)
        prompts={i:render(e.spec,s['full'],s['act'],s['goal'],s['menu'])
                 for i,s in enumerate(states) if s['active']}
        for attempt in (0,1):
            todo=[i for i in active if cmds[i] is None]
            if not todo:break
            ps=[]
            for i in todo:
                r=results[i]
                seed=(3221000,3222000)[stream]+(r['scene']*8+r['rank'])*6+t*2+attempt
                ps.append(e.make(temperature=.85,top_p=1.,top_k=-1,max_tokens=640,seed=seed))
            replies=e.llm.generate([prompts[i] for i in todo],ps,lora_request=e.current,use_tqdm=False)
            for i,x in zip(todo,replies,strict=True):
                y=x.outputs[0]
                assert len(x.prompt_token_ids)+640<=20480
                results[i]['tokens']+=len(y.token_ids)
                results[i]['calls']+=1
                cmds[i],_=pick(y.text,states[i]['menu'])
        for i in active:
            s=states[i]
            if cmds[i] is None:
                s['active']=False
                results[i]['usable']=t
                continue
            assert cmds[i] in s['menu']
            nxt=apply(s['state'],cmds[i])
            gain=nxt['value']-s['state']['value']
            assert 0<=gain<=1
            results[i]['gain'][t]=gain
            s['state']=nxt
            s['act'].append(cmds[i])
            steps+=1
        if not any(cmds):break
        ans=sim.send('step',cmds,audit=False)
        for i in active:
            if cmds[i] is None:continue
            after,flag=ans[i]
            assert flag is None
            receive(states[i],after)
            if after is None:results[i]['ended']=1
    return dict(rows=results,steps=steps)
