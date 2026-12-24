"""Two-card pilot. Native scores flow only to non-updating audits."""
from pathlib import Path
import json, os, random, re, subprocess, sys, time, math
import torch
from agent import Agent,Bank

slot=os.environ['SLOT']
arms={'5':['A','R'],'7':['S','H']}[slot]
out=Path('output')
manifest=json.load(open('cohort.json'))
N=4
G=4
LIMIT=50
seed=30941

def emit(path,**record):
    with path.open('a') as f:
        f.write(json.dumps(dict(at=time.time(),**record))+'\n')
def save(name,data):
    dst=out/name
    tmp=dst.with_suffix('.writing')
    tmp.write_text(json.dumps(data))
    tmp.replace(dst)
def task(b,k,i):
    return (manifest[b][k][i],f'{b}/{k}/{i}')
def message(stage,*args):
    print(time.strftime('%FT%TZ',time.gmtime()),stage,*args,flush=True)

class Simulator:
    def __init__(self):
        self.pool=[]
        for _ in range(4):
            self.pool.append(subprocess.Popen(['./simenv/bin/python','-B','-u','world.py'],
                             stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,
                             env={**os.environ,'CUDA_VISIBLE_DEVICES':''}))
    def send(self,kind,items,audit=False):
        for i,p in enumerate(self.pool):
            row=items[i::4]
            key='ids' if kind=='start' else 'actions'
            p.stdin.write(json.dumps({'op':kind,key:row,'audit':audit})+'\n')
            p.stdin.flush()
        result=[None]*len(items)
        for i,p in enumerate(self.pool):
            answer=p.stdout.readline()
            if not answer:raise RuntimeError('environment worker ended')
            result[i::4]=json.loads(answer)
        return result
    def close(self):
        for p in self.pool:p.stdin.close()
        for p in self.pool:p.wait(timeout=20)

def observe(s,obs,t):
    feedback,menu=obs
    if t==0:
        assert 'Your task is to:' in feedback
        context,goal=feedback.rsplit('Your task is to:',1)
        s['goal']=goal.strip()
        s['words']=set(re.findall(r'[a-z0-9]+',goal.lower()))
        feedback=context
    s['obs'].append(feedback[:700])
    # All legal actions, no expert, hidden task tags or pre-filled arguments.
    random.Random(728+t).shuffle(menu)
    s['menu']=menu

def credit(s,act):
    """Partial process feedback from the user text and a selected legal action.
    Calculated BEFORE requesting the transition, never from done/won/score."""
    words=s['words']
    tokens=act.lower().split()
    v=tokens[0]
    if len(tokens)<3 or tokens[1] not in words:return
    obj=' '.join(tokens[1:3])
    old=s['value']
    if v=='take':
        s['held']=obj
        s['taken'].add(obj)
    elif v in ('clean','heat','cool') and (v in words or (v=='heat' and 'hot' in words)):
        if s['held']==obj:s['changed'].add(obj)
    elif v=='use' and s['held'] and ('examine' in words or 'look' in words):
        s['placed'].add(s['held'])
    elif v=='put' and s['held']==obj:
        if tokens[-2] in words and (not words.intersection({'clean','hot','heat','cool'}) or obj in s['changed']):
            s['placed'].add(obj)
        s['held']=None
    count=2 if 'two' in words else 1
    change=bool(words.intersection({'clean','heat','hot','cool'}))
    # Count a milestone at most once per distinct object. No time/repetition reward.
    s['value']=(min(count,len(s['taken']))+min(count,len(s['placed']))+
                int(bool(s['changed']) and change))/(2*count+int(change))
    if s['value']>old:s['evidence'].append(act)

def play(agent,sim,bank,ids,arm,stage,train=False,batch=0):
    paths=[ident[0] for ident in ids]
    observations=sim.send('start',paths,not train)
    states=[]
    for j,obs in enumerate(observations):
        state=dict(actions=[],obs=[],done=False,won=False,value=0.,held=None,
                   taken=set(),changed=set(),placed=set(),evidence=[],
                   rng=random.Random(seed+stage*10000+batch*100+j))
        observe(state,obs,0)
        states.append(state)
    if train:
        for first in range(0,len(ids),G):
            assert len({states[j]['goal'] for j in range(first,first+G)})==1
    logs=[]
    for t in range(LIMIT):
        live=[j for j,s in enumerate(states) if not s['done']]
        if not live:break
        picks,frame=agent.sample([states[j] for j in live],bank,arm,train)
        if train: logs.append((live,frame))
        actions=[None]*len(states)
        for j,pick in zip(live,picks):
            s=states[j]
            act=s['menu'][pick]
            actions[j]=act
            if train:credit(s,act)
            s['actions'].append(act)
        outputs=sim.send('step',actions)
        for j in live:
            obs,win=outputs[j]
            s=states[j]
            if obs is None:
                s['done']=True
                if not train:s['won']=int(win)
            else:
                observe(s,obs,t+1)
    if not train:
        return [{'id':ident[1],'win':int(st['won']),'steps':len(st['actions'])} for ident,st in zip(ids,states)]
    rewards=[st['value'] for st in states]
    stat=agent.update(logs,rewards,G,bank)
    stat['offsets']=sum(int((b[2].norm(dim=1)>1e-7).sum()) for _,b in logs)
    stat['argmax_flips']=sum(int(b[-1]) for _,b in logs)
    bank.finish(states,rewards)
    return dict(**stat,returns=rewards,avg=sum(rewards)/len(rewards),axis=bank.u is not None)

def audit(agent,sim,tasks,key):
    rows=[]
    start=time.time()
    for lo in range(0,len(tasks),16):
        rows.extend(play(agent,sim,None,tasks[lo:lo+16],'none',0))
        message('audit',key,len(rows),len(tasks),'success',sum(t['win'] for t in rows))
    data=dict(key=key,rows=rows,n=len(rows),win=sum(t['win'] for t in rows),seconds=time.time()-start)
    save(key+'.json',data)

def iteration(agent,sim,arm):
    if (out/(arm+'.done')).exists():return
    agent.reset()
    bank=Bank()
    runlog=out/(arm+'.jsonl')
    restart=out/(arm+'.pt')
    st=0
    if restart.is_file():
        record=torch.load(restart,map_location='cuda:0',weights_only=True)
        assert record['arm']==arm
        st=record['next_stage']
        with torch.no_grad():
            for p,q in zip(agent.params,record['params'],strict=True):p.copy_(q)
        agent.opt.load_state_dict(record['optimizer'])
        bank.example=record['example']
        bank.u,bank.random_axis=record['u'],record['random']
        bank.seed.set_state(record['rng'].cpu())
        agent.tokens=record['tokens']
    message('begin',arm,st)
    for stage in range(st,12):
        fam=stage%6
        base=stage//6*12
        tic=time.time()
        for batch in range(3):
            tasks=[task(fam,'fit',base+batch*N+i) for i in range(N) for _ in range(G)]
            report=play(agent,sim,bank,tasks,arm,stage,True,batch)
            emit(runlog,stage=stage,batch=batch,arm=arm,tokens=agent.tokens,
                 allocated=torch.cuda.max_memory_allocated(),**report)
            message('update',arm,stage,batch,report['active'],round(report['avg'],4),
                    'logp_err',report['max_error'],'peak',torch.cuda.max_memory_allocated())
        audit(agent,sim,[task(fam,'probe',k) for k in range(6)],f'{arm}.block{stage:02}')
        pending=restart.with_suffix('.pending')
        torch.save(dict(arm=arm,next_stage=stage+1,params=[p.detach() for p in agent.params],
                  optimizer=agent.opt.state_dict(),example=bank.example,u=bank.u,random=bank.random_axis,
                  rng=bank.seed.get_state(),tokens=agent.tokens),pending)
        pending.replace(restart)
        message('stage',arm,stage,round(time.time()-tic,2))
    audit(agent,sim,dev,arm+'.final')
    (out/(arm+'.done')).write_text(str(time.time()))

dev=[task(f,'probe' if j<6 else 'held',j if j<6 else j-6) for j in range(20) for f in range(6)]
def main():
    assert len(dev)==120 and len({r[0] for r in dev})==120
    assert torch.cuda.device_count()==1
    sim=Simulator()
    try:
        agent=Agent()
        base='base'+slot
        if not (out/(base+'.json')).exists():
            agent.reset()
            audit(agent,sim,dev[:60] if slot=='5' else dev[60:],base)
        for arm in arms:iteration(agent,sim,arm)
        (out/(slot+'.done')).write_text(str(time.time()))
    finally:
        sim.close()
if __name__=='__main__':main()
