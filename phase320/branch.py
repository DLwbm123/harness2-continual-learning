"""Reconstruct one copy of each prefix and follow one proposed action."""
from select_action import apply
from template import render,pick

def replay(sim,spec,cases,arms):
    shells=[dict(full=[],act=list(c['history']),state=c['state']) for c in cases]
    obs=sim.send('start',[c['source'] for c in cases],audit=False)
    assert len(obs)==len(cases)==len(arms)
    steps=0
    for t in range(max(c['turn'] for c in cases)+1):
        act=[None]*len(cases)
        for h,(c,s) in enumerate(zip(cases,shells)):
            if t>c['turn']:continue
            text,menu=obs[h]
            assert tuple(sorted(menu))==c['menus'][t]
            s['full'].append(text)
            if c['turn']==t:
                goal=s['full'][0].rsplit('Your task is to:',1)[1].strip()
                assert render(spec,s['full'],s['act'],goal,sorted(menu))==c['prompt']
                s['goal']=goal
                act[h]=c['commands'][2*arms[h]]
                nxt=apply(s['state'],act[h])
                assert abs(nxt['value']-s['state']['value'])<1.e-9
                s['state']=nxt
                s['act'].append(act[h])
            else:act[h]=s['act'][t]
            assert act[h] in menu
            steps+=1
        ans=sim.send('step',act,audit=False)
        for h,c in enumerate(cases):
            if act[h] is None:continue
            after,flag=ans[h]
            assert flag is None
            if t<c['turn']:
                assert after is not None
                obs[h]=after
            else:accept(shells[h],after)
    return shells,steps

def accept(s,obs):
    s['active']=obs is not None
    if s['active']:
        s['full'].append(obs[0])
        s['menu']=sorted(obs[1])
        assert s['menu']

def rollout(sim,engine,j,start,cases,arms):
    state,steps=replay(sim,engine.spec,cases,arms)
    result=[dict(index=start+h,arm=a,call=0,tokens=0,gain=[0.]*3,usable=3,ended=0)
            for h,a in enumerate(arms)]
    for t in range(3):
        active=[h for h,s in enumerate(state) if s['active']]
        if not active:break
        cmds=[None]*len(cases)
        prompts={h:render(engine.spec,state[h]['full'],state[h]['act'],state[h]['goal'],state[h]['menu'])
                 for h in active}
        for attempt in (0,1):
            todo=[h for h in active if cmds[h] is None]
            if not todo:break
            seeds=[3200000+j*4096+(start+h)*8+2*t+attempt for h in todo]
            replies=engine.draw([prompts[h] for h in todo],seeds)
            for h,(answer,n) in zip(todo,replies,strict=True):
                result[h]['tokens']+=n
                result[h]['call']+=1
                cmds[h],_=pick(answer,state[h]['menu'])
        for h in active:
            s=state[h]
            if cmds[h] is None:
                result[h]['usable']=t
                s['active']=False
                continue
            assert cmds[h] in s['menu']
            nxt=apply(s['state'],cmds[h])
            delta=nxt['value']-s['state']['value']
            assert 0<=delta<=1
            result[h]['gain'][t]=delta
            s['state']=nxt
            s['act'].append(cmds[h])
            steps+=1
        if not any(cmds):break
        answers=sim.send('step',cmds,audit=False)
        for h in active:
            if cmds[h] is None:continue
            after,flag=answers[h]
            assert flag is None
            accept(state[h],after)
            if after is None:result[h]['ended']=1
    return dict(rows=result,steps=steps)
