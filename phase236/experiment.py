"""Paired rank-four streams, a separate decoder row, and two genuine subsequent updates."""
import time
import torch
import numpy as np

from runner import tr,m,setup,inputs,Censored,HERE,done,write_group,prior
from stream import prefix,ordinary,decisions,exact
from activation import load,opportunities,teach
from rowstep import advance,correct,projected

RAW='O P F Z H T UF UZ UH UT AT'.split()
EXTRA='C B I L D R S D7 D8 HD AD'.split()
ARMS=RAW+EXTRA
DIAG='D I L R S HD AD'.split()


def initial(cache,bank,c,j,plans,targets,seed,original,axis):
    order=cache.order[j]
    active=cache.choose(plans[order[0]][0][0])
    earlier=[]
    start,post=prefix(cache,plans,targets,order,original,earlier,seed)
    def current(i):
        assert 0<=i<=5
        return plans[order[i]][0]
    def step(state,i,lesson=None):
        return ordinary(cache,state,current(i),targets[order[i]],original,lesson)
    generated,info=opportunities(cache,bank,c,j,current,axis,earlier)
    one,n=prior.lesson(cache,current(4),c,j,0)
    assert n==info['schedule'][0]
    items={'H':one if n else None,'U':generated['U'],'A':generated['A']}
    p5=step(start,4)
    p=step(p5,5)
    post[order[4]]=cache.predict(p5,plans[order[4]][2])[0]
    chosen,_=teach(start,step,current,p,axis,items)
    frozen=[p,*chosen['H'],*chosen['U'],chosen['A'][-1]]
    states=dict(zip(RAW[1:],frozen))
    assert len(states)==len(frozen)
    residuals={}
    for name in ('T','UT','AT'):
        v=tr.row(states[name],axis)-tr.row(p,axis)
        residuals[name]=(p,v)
        test=projected((p,v),axis)
        direct=tr.project(tr.row(states[name],axis),axis)
        assert all(torch.equal(a,b) for a,b in zip(test,direct))
    extra={key:residuals[{'HD':'T','AD':'AT'}.get(key,'UT')] for key in EXTRA}
    return active,post,states,extra,n


def later(cache,states,extra,n,axis,plan,obj,original,c,j,h):
    memo={}
    out={}
    for name,x in states.items():
        if id(x) not in memo:
            memo[id(x)]=ordinary(cache,x,plan,obj,original)
        out[name]=memo[id(x)]
    nxt={'C':(out['P'],extra['C'][1])}
    training={}
    stats={}
    for key in ['D','B','I','L','R','S','HD','AD']:
        pair=extra[key]
        if n==0 and key!='AD':
            nxt[key]=(out['P'],pair[1])
            if key in DIAG:
                stats[key]=np.zeros(16)
            continue
        if id(pair) not in training:
            training[id(pair)]=advance(cache,*pair,axis,plan,obj,original)
        data=training[id(pair)]
        if key=='B':
            nxt[key]=(data[1],pair[1])
            continue
        control=None
        if key in ('R','S'):
            control=(int(stats['D'][4]),nxt['D'][1].norm())
        nxt[key],stats[key]=correct(data,pair[1],key,236800+c*1000+j*10+h,control)
    if h==0:
        nxt['D7']=nxt['D']
        nxt['D8']=nxt['B']
    else:
        assert extra['D7'] is extra['D'] and extra['D8'] is extra['B']
        nxt['D7']=(nxt['D'][0],extra['D'][1])
        if n:
            data=training[id(extra['B'])]
            nxt['D8'],_=correct(data,extra['B'][1],'D',0)
        else:
            nxt['D8']=nxt['B']
    assert np.isclose(stats['D'][7],stats['S'][7],atol=1.e-10)
    assert stats['D'][4]==stats['R'][4]
    return out,nxt,np.stack([stats[k] for k in DIAG])


def one(cache,bank,c,j,plans,targets,seed,cond,fresh,save):
    order=cache.order[j]
    axis=tr.discriminant(cache)
    orig=cond==0
    active,post,states,extra,n=initial(cache,bank,c,j,plans,targets,seed,orig,axis)
    old=np.concatenate([q[2] for q in plans])
    empty=np.empty(0,dtype=int)
    audit,history,new=[],[],[]
    stored=save and bool(n) and fresh is not None
    for h in range(3):
        t=order[5+h]
        if h:
            states,extra,info=later(cache,states,extra,n,axis,plans[t][0],targets[t],orig,c,j,h-1)
            audit.append(info)
        if fresh is None:
            continue
        writes=[tr.project(tr.row(states[k],axis),axis) for k in RAW[1:]]
        writes.extend(projected(extra[k],axis) for k in EXTRA)
        if stored and h!=1:
            stem='early' if h==0 else 'w'
            torch.save((torch.as_tensor(active),*(v.cpu().clone() for v in m.cat(writes))),
                       HERE/f'{stem}{cond}_{c}_{j}.pt')
        def evaluate(where):
            return decisions(cache,states['P'],writes,where,empty,empty)
        history.append(evaluate(old))
        post[t]=history[-1][:,cache.rr[old,1]==t]
        new.append(np.stack([evaluate(v) for v in fresh],1))
    result=dict(counts=np.array([n,0]),checks=np.stack(audit),stored=stored)
    if fresh is not None:
        post=[np.tile(x,(len(ARMS),1)) if x.ndim==1 else x for x in post]
        result.update(post=np.concatenate(post,1),final=history[-1],before=np.stack(history[:2]),
                      transfer=new[-1],pretransfer=np.stack(new[:2]))
    return result,stored


def main(seed,job=None):
    assert seed in (350,351,352)
    start=time.time()
    cache,groups,plans=setup()
    bank=load(cache)
    fresh=None
    bad=[]
    if job is not None:
        _,fresh,mismatch=inputs(cache,plans,job,True,replay=exact.replay)
        bad=mismatch.tolist()
    for c,group in enumerate(groups):
        targets=[Censored(q[0]) for q in group]
        sets=[]
        for t in (0,1):
            save=True
            out=[]
            for j in range(64):
                u,stored=one(cache,bank,c,j,plans[c],targets,seed,t,fresh,save)
                save=save and not stored
                out.append(u)
                if j==0 or j%16==15:
                    print('progress',c,t,j+1,round(time.time()-start,1),flush=True)
            assert job is None or not save
            sets.append({k:np.stack([x[k] for x in out]) for k in out[0]})
        write_group(c,order=cache.order,**{k:np.stack([v[k] for v in sets]) for k in sets[0]})
    done(start,train_gt=False,arms=ARMS,slots=list(range(1,len(ARMS))),diagnostic=DIAG,
         seed=seed,streams=128,inputs=job,writes_at=6,horizons=[0,1,2],mismatch=bad)
