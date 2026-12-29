"""Training-only decision forks. The environment worker has audit disabled."""
from io328 import *
import devices
from engine import Actor,render,pick,add,segment,SamplingParams
from progress import level,stage
import advice

def make(e,items):
    vals=e.sim.send('start',[v['id'] for v in items],False)
    states=[]
    for row,(text,menu) in zip(items,vals,strict=True):
        assert 'Your task is to:' in text
        goal=text.rsplit('Your task is to:',1)[1].strip()
        states.append(dict(goal=goal,q=row['q'],rep=row['rep'],obs=[text],menu=sorted(menu),
                           steps=[],end=False,invalid=False,seen=set()))
    return states

def send(e,ss,cmds):
    ret=e.sim.send('step',cmds,False)
    for s,a,r in zip(ss,cmds,ret,strict=True):
        if a is None:
            assert r is None
            continue
        assert not s['end'] and a in s['menu'] and r[1] is None
        x=r[0]
        s['steps'].append(dict(valid=True,act=a,menu=s['menu'],obs=x[0] if x else '',
                               after=sorted(x[1]) if x else None))
        if x:
            s['menu']=sorted(x[1])
            s['obs'].append(x[0])
        else:s['end']=True

def plain(e,s):
    return render(e.spec,s['obs'],[v['act'] for v in s['steps']],s['goal'],s['menu'])

def decode(e,net,requests):
    # (state,prompt,seed,retain_reply)
    replies=[None]*len(requests)
    for attempt in range(2):
        todo=[i for i,x in enumerate(replies) if x is None]
        if not todo:break
        params=[SamplingParams(temperature=.85,max_tokens=640,top_p=1.,top_k=-1,
                               seed=requests[i][2]+attempt) for i in todo]
        outputs=e.generate([requests[i][1] for i in todo],params,net)
        for i,y in zip(todo,outputs,strict=True):
            s,question,_,keep=requests[i]
            outp=y.outputs[0]
            e.cost[0]+=1
            e.cost[1]+=len(outp.token_ids)
            a,_=pick(outp.text,s['menu'])
            if not a:continue
            if keep:assert e.tokens(question)==list(y.prompt_token_ids)
            replies[i]=(a,segment(e.tok,outp,a) if keep else None)
    return replies

def collect(e,ss,bank):
    pairs=[]
    for t in range(24):
        req=[];loc={}
        for i,s in enumerate(ss):
            if s['end'] or s['invalid']:continue
            q,r=s['q'],s['rep']
            key=3310000+10000*q+1000*r+4*t
            extra,rec=advice.suggest(bank,s['goal'],s['menu'],s['steps'],key)
            assert (not rec and not extra) or (rec in s['menu'] and extra)
            j=stage(s['goal'],s['steps'])
            prompt=plain(e,s)
            use=bool(rec and j not in s['seen'])
            loc[i]=(len(req),use,rec,j,prompt)
            req.append((s,add(prompt,extra),key,use))
            if use:req.append((s,prompt,key,True))
        if not req:break
        y=decode(e,'r3',req)
        acts=[None]*len(ss)
        for i,(offset,use,rec,j,prompt) in loc.items():
            s=ss[i]
            if y[offset] is None:
                s['invalid']=True
                continue
            a,reply=y[offset]
            acts[i]=a
            if not use or a!=rec or not reply or not y[offset+1]:continue
            b,other=y[offset+1]
            if a==b or not other:continue
            s['seen'].add(j)
            pairs.append(dict(q=s['q'],rep=s['rep'],stage=j,t=t,goal=s['goal'],init=s['obs'][0],
                              prefix=s['steps'][:],menu=s['menu'],acts=[a,b],
                              p=e.tokens(prompt),y=reply,z=other))
        send(e,ss,acts)
        if (t+1)%6==0:log('collect',t+1,len(pairs),e.cost)
    return pairs

def fork(e,part,items):
    # Four lanes per point. Repeat 0/1, then advice vs ordinary.
    entries=[dict(id=part[d['q']],q=d['q'],rep=r) for d in items for r in range(2) for _ in range(2)]
    ss=make(e,entries)
    for i,s in enumerate(ss):
        d=items[i//4]
        assert s['goal']==d['goal'] and s['obs'][0]==d['init']
    for t in range(max(d['t'] for d in items)):
        send(e,ss,[items[i//4]['prefix'][t]['act'] if t<items[i//4]['t'] else None for i in range(len(ss))])
    for i,s in enumerate(ss):
        d=items[i//4]
        assert d['prefix']==s['steps'] and d['menu']==s['menu'] and not s['end']
        assert e.tokens(plain(e,s))==d['p']
    send(e,ss,[items[i//4]['acts'][i%2] for i in range(len(ss))])
    for t in range(1,8):
        which=[];req=[]
        for i,s in enumerate(ss):
            if s['end'] or s['invalid']:continue
            d=items[i//4]
            seed=4310000+d['idx']*1000+s['rep']*100+t*4
            which.append(i)
            req.append((s,plain(e,s),seed,False))
        if not req:break
        outputs=decode(e,'r3',req)
        acts=[None]*len(ss)
        for i,x in zip(which,outputs,strict=True):
            if x is None:
                ss[i]['invalid']=True
                ss[i^1]['invalid']=True
            else:acts[i]=x[0]
        acts=[None if s['invalid'] else a for s,a in zip(ss,acts,strict=True)]
        send(e,ss,acts)
    rows=[]
    for n,d in enumerate(items):
        lanes=ss[4*n:4*n+4]
        def gain(s,k):return sum(level(s['goal'],s['steps'][:k]))
        imm=[gain(s,d['t']+1) for s in lanes]
        assert imm[:2]==imm[2:]
        ends=[gain(s,None) for s in lanes]
        row=dict(idx=d['idx'],q=d['q'],rep=d['rep'],stage=d['stage'],t=d['t'],
                 start=sum(level(d['goal'],d['prefix'])),immediate=imm[:2],
                 ends=[ends[:2],ends[2:]],horizon=[len(s['steps'])-d['t'] for s in lanes],
                 cutoff=[lanes[i]['invalid'] for i in (0,2)])
        rows.append(dict(stats=row,suffixes=[s['steps'][d['t']:] for s in lanes]))
    return rows

def summary(s):
    return dict(q=s['q'],rep=s['rep'],length=len(s['steps']),invalid=s['invalid'],
                level=level(s['goal'],s['steps']))

def gather(e,part):
    bank=advice.build()
    items=[dict(q=i,id=x,rep=r) for i,x in enumerate(part) for r in range(2)]
    records=[];paths=[]
    for k in range(0,len(items),4):
        key=out('draft'+str(k))
        if not key.exists():
            ss=make(e,items[k:k+4])
            pairs=collect(e,ss,bank)
            save(key,dict(pairs=pairs,paths=[summary(s) for s in ss],cost=e.cost))
        packet=read(key)
        records+=packet['pairs']
        paths+=packet['paths']
    for i,d in enumerate(records):d['idx']=i
    save(out('choices'),records)
    save(out('paths'),paths)
    log('decisions',len(records))
    rows=[]
    for k in range(0,len(records),2):
        key=out('pair'+str(k))
        if not key.exists():save(key,fork(e,part,records[k:k+2]))
        rows.extend(z['stats'] for z in read(key))
        log('checked',len(rows),len(records),e.cost)
    save(out('forks'),rows)
    save(out('cost'),e.cost)

def develop(e,net,part):
    items=[dict(q=i,id=x,rep=r) for i,x in enumerate(part) for r in range(2)]
    res=[]
    for k in range(0,len(items),8):
        ss=make(e,items[k:k+8])
        for t in range(24):
            which=[i for i,s in enumerate(ss) if not s['invalid'] and not s['end']]
            if not which:break
            req=[(s,plain(e,s),5310000+s['q']*10000+s['rep']*1000+4*t,False)
                 for s in (ss[i] for i in which)]
            acts=[None]*len(ss)
            for i,v in zip(which,decode(e,net,req),strict=True):
                if v:acts[i]=v[0]
                else:ss[i]['invalid']=True
            send(e,ss,acts)
        res.extend(dict(summary(s),steps=s['steps']) for s in ss)
        log('review',net,len(res),e.cost)
    save(out('review'+net),res)

if __name__=='__main__':
    parts=read('parts.json')
    e=Actor()
    e.cost=[0,0]
    try:
        if not Path('sealed').exists():gather(e,parts['train'])
        else:
            for k in dict.fromkeys(read('sealed').values()):
                if not out('review'+k).exists():develop(e,k,parts['dev'])
    finally:e.sim.close()
