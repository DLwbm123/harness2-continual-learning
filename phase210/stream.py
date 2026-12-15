"""Shared prefix, teach at step 5, commit at step 6 and keep training normally."""
import time
import torch
import numpy as np
from runner import m,setup,inputs,extend,Censored,tr,est,ROOT,HERE,done,write_group,prior
from imprint import ordinary
import exact


def neutral(lesson,normal):
    ids,label,weight=lesson
    offset=len(normal[0])
    y=label[offset:]
    assert torch.all(y[::2]+y[1::2]==1) and torch.equal(weight[offset::2],weight[offset+1::2])
    out=label.clone()
    out[offset:]=.5
    return ids,out,weight


def center(p,f,z):
    return tuple((x.double()+(y.double()-w.double())).float() for x,y,w in zip(p,f,z))


@torch.no_grad()
def decisions(cache,plain,writes,idx,shifts,slots):
    # Use exactly the same batch size, previous-task equation and new-task fused kernel.
    bundles=[]
    for j in range(0,len(writes),8):
        xs=writes[j:j+8]
        bundles.append((m.cat(xs+[xs[0]]*(8-len(xs))),len(xs)))
    values=[]
    for i in range(0,len(idx),512):
        sel=idx[i:i+512]
        score=exact.score if cache.rr[sel[0],0]==-5 else est.score
        z=torch.cat([score(cache,plain,sel)]+[score(cache,b,sel)[:n] for b,n in bundles]).cpu().numpy()
        assert np.isfinite(z).all()
        if len(slots):
            z=np.concatenate([z,z[slots]-shifts[:,None]])
        values.append(z>0)
    return np.concatenate(values,1)


def prefix(cache,plans,targets,order,original,record,seed):
    post=[None]*8
    if seed==350:
        state=m.initial()
    else:
        rng=torch.Generator(device='cuda').manual_seed(seed)
        a=torch.randn(1,m.E,m.R,m.I,device='cuda',generator=rng)/np.sqrt(m.I)
        b=torch.zeros(1,m.E,m.H,m.R,device='cuda')
        state=a,b
    for t in order[:4]:
        state=ordinary(cache,state,plans[t][0],targets[t],original)
        record.append(state)
        post[t]=cache.predict(state,plans[t][2])[0]
    return state,post


def run(method,bank,cache,c,j,plans,targets,checks,fresh,cond,save):
    order=cache.order[j]
    active=cache.choose(plans[order[0]][0][0])
    earlier=[]
    state,post=prefix(cache,plans,targets,order,cond==0,earlier,getattr(method,"SEED",350))
    probes=[(plans[t][1][0],checks[t]) for t in order[:6]]
    axis=tr.discriminant(cache)
    # Restrict the decision function to data from the first six tasks.
    fitting=[(plans[t][0],targets[t]) for t in order[:6]]
    def step(model,u,lesson=None):
        return ordinary(cache,model,*fitting[u],cond==0,lesson)
    def current(t):
        assert 0<=t<=5
        return fitting[t][0]
    def get_saved():
        return prior.lesson(cache,current(4),c,j,0)
    curve=getattr(method,'CURVE',[])
    extra={'earlier':earlier} if curve else {}
    models,plain5,count,info=method.branch(cache,bank,c,j,state,step,current,get_saved,probes,axis,**extra)
    is_empty=not count and not curve
    middle=[]
    post[order[4]]=cache.predict(plain5,plans[order[4]][2])[0]
    assert len(models)==len(method.RAW)-1
    if is_empty:
        assert all(s is models[0] for s in models)
    old=np.concatenate([q[2] for q in plans])
    exits=[]
    transfers=[]
    intercepts=[]
    stored=save and method.representative(count,info)
    slots=np.asarray([s[1] for s in method.CORR],dtype=int)
    for h in range(3):
        t=order[5+h]
        if h:
            def advance(x):
                if curve:
                    from runner import fit_trace,update
                    if cond==0:
                        return fit_trace(cache,x,plans[t][0],.0005)[0]
                    return update.fit(cache,x,plans[t][0],targets[t],trace=True)
                return [ordinary(cache,x,plans[t][0],targets[t],cond==0)]
            # Avoid recomputing identical no-op trajectories.
            updated={}
            for x in models:
                if id(x) not in updated:
                    updated[id(x)]=advance(x)
            paths=[updated[id(x)] for x in models]
            if curve:
                steps=[]
                for intermediate in (1,2):
                    interim=[tr.project(tr.row(paths[method.RAW.index(k)-1][intermediate],axis),axis) for k in curve]
                    blank=np.empty(0,dtype=int)
                    vals=decisions(cache,paths[0][intermediate],interim,old,blank,blank)[1:]
                    steps.append(vals)
                middle.append(np.stack(steps))
            models=[z[-1] for z in paths]
        writes=[tr.project(tr.row(v,axis),axis) for v in models]
        offsets={}
        for _,_,k in method.CORR:
            if k not in offsets:
                offsets[k]=est.calibrate(cache,writes[0],writes[k-1],probes)[2]
        delta=np.asarray([offsets[k] for _,_,k in method.CORR],dtype=float)
        intercepts.append(delta)
        if stored and h!=1:
            stem='early' if h==0 else 'w'
            torch.save((torch.as_tensor(active),*(u.cpu().clone() for u in m.cat(writes))),
                       HERE/f'{stem}{cond}_{c}_{j}.pt')
        def evaluate(where):
            z=decisions(cache,models[0],writes,where,delta,slots)
            if is_empty:
                assert (z[1:]==z[1]).all()
            return z
        exits.append(evaluate(old))
        transfers.append(np.stack([evaluate(v) for v in fresh],1))
        post[t]=exits[-1][:,cache.rr[old,1]==t]
    post=[np.tile(v,(len(exits[0]),1)) if v.ndim==1 else v for v in post]
    if curve:
        info['middle']=np.stack(middle)
    return dict(counts=np.array([count,0]),post=np.concatenate(post,1),final=exits[-1],
                transfer=transfers[-1],before=np.stack(exits[:2]),pretransfer=np.stack(transfers[:2]),
                offsets=np.stack(intercepts),stored=np.array(stored),**info),stored


def main(method,job,**kwargs):
    begin=time.time()
    cache,groups,plans=setup()
    bank=method.load(cache,**kwargs)
    _,fresh,bad=inputs(cache,plans,job,True,replay=exact.replay)
    arms=method.RAW+[s[0] for s in method.CORR]
    assert arms[:2]==['O','P'] and len(arms)==len(set(arms))
    for c,group in enumerate(groups):
        targets=[Censored(q[0]) for q in group]
        checks=[Censored(q[2]) for q in group]
        result=[]
        for cond in (0,1):
            store=True
            trials=[]
            for j in range(64):
                out,saved=run(method,bank,cache,c,j,plans[c],targets,checks,fresh,cond,store)
                trials.append(out)
                store=store and not saved
                if j%16==15 or j==0:
                    print('progress',c,cond,j+1,round(time.time()-begin,1),flush=True)
            assert not store
            result.append({key:np.stack([t[key] for t in trials]) for key in trials[0]})
        write_group(c,order=cache.order,**{k:np.stack([r[k] for r in result]) for k in result[0]})
    done(begin,train_gt=False,arms=arms,slots=list(range(1,len(method.RAW))),
         offset_slots=[s[1] for s in method.CORR],offset_from=[s[2] for s in method.CORR],
         curve=getattr(method,"CURVE",[]),seed=getattr(method,"SEED",350),streams=128,inputs=job,writes_at=6,horizons=[0,1,2],mismatch=bad.tolist())
