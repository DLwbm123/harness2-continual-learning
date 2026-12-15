"""True post-write updates. The edited factors remain trainable, without retrieving examples."""
import time
import numpy as np
import torch
from runner import m,setup,inputs,extend,Censored,tr,est,ROOT,HERE,done,write_group
from loop import deploy,append_context
from imprint import start,write,ordinary,propose
import exact

ARMS=list('OPFYDMLUXAN')


def run(cache,c,j,plans,targets,checks,fresh,pairs,context,cond,save,method=propose,arms=ARMS,
        reference=4,factor=None,threshold=False,starter=start,adjust=None):
    active,count,paths,states,post=starter(cache,c,j,plans,targets,cond==0)
    order=cache.order[j]
    probes=[(plans[t][1][0],checks[t]) for t in order[:6]]
    spec=cache.rr[plans[order[5]][0][0][0],5]
    axis=states[-1][-1]
    if factor is None:
        changes,info=method(cache,states,probes,pairs[spec],context[spec])
        models=[paths[0],paths[max(paths)]]
        diag=[]
        for v in changes:
            edited,d=write(paths[0],v,axis)
            diag.append(d)
            models.append(edited)
    else:
        if getattr(factor,'uses_replay',False):
            replay=[(plans[t][0],targets[t]) for t in order[:4]]
            models,diag,info=factor(cache,paths,states,probes,pairs[spec],context,replay,cond==0)
        else:
            models,diag,info=factor(cache,paths,states,probes,pairs[spec],context[spec])
    extended=0 if adjust is None else len(adjust.slots)
    assert len(models)==len(arms)-3-int(threshold)-extended
    offsets=[]
    exits=[]
    fresh_exits=[]
    calibrations=[]
    edits=[]
    old=np.concatenate([q[2] for q in plans])
    stored=save and count>0
    for h in range(3):
        t=order[5+h]
        if h:
            def step(model):
                return ordinary(cache,model,plans[t][0],targets[t],cond==0)
            if count:
                models=[step(model) for model in models]
            else:
                models=[step(models[0])]*len(models)
        rows=torch.stack([tr.row(v,axis) for v in models])
        edits.append((rows-rows[:1]).norm(dim=(1,2)).cpu().numpy())
        writes=[tr.project(row,axis) for row in rows]
        affine=est.calibrate(cache,writes[0],writes[reference-1],probes)
        calibrations.append(affine)
        correction=None
        if adjust is not None:
            values=adjust(cache,writes,probes,offsets)
            offsets.append(values)
            correction=(adjust.slots,values)
        def evaluate(pos):
            return deploy(cache,models[0],writes,pos,affine,reference=reference,threshold=threshold,correction=correction)
        if stored and h in (0,2):
            stem='w' if h==2 else 'early'
            torch.save((torch.as_tensor(active),*(u.cpu().clone() for u in m.cat(writes))),
                       HERE/f'{stem}{cond}_{c}_{j}.pt')
        exits.append(evaluate(old))
        fresh_exits.append(np.stack([evaluate(v) for v in fresh],1))
        post[t]=exits[-1][:,cache.rr[old,1]==t]
        if not count:
            for a in (exits[-1],fresh_exits[-1]):
                assert (a[1:]==a[1]).all()
    post=[np.tile(v,(len(arms),1)) if v.ndim==1 else v for v in post]
    if offsets:
        info['offsets']=np.stack(offsets)
    return dict(counts=np.array([count,0]),final=exits[-1],post=np.concatenate(post,1),
                transfer=fresh_exits[-1],stored=np.asarray(stored),affine=np.stack(calibrations),
                extent=np.stack(edits),norms=torch.stack(diag).cpu().numpy(),
                before=np.stack(exits[:2]),pretransfer=np.stack(fresh_exits[:2]),**info),stored


def main(job=180,method=propose,arms=ARMS,reference=4,factor=None,threshold=False,loader=append_context,starter=start,adjust=None):
    begin=time.time()
    cache,groups,plans=setup()
    context=loader(cache)
    pairs,fresh,bad=inputs(cache,plans,job,True,replay=exact.replay)
    for c,group in enumerate(groups):
        targets=[Censored(q[0]) for q in group]
        checks=[Censored(q[2]) for q in group]
        results=[]
        for cond in (0,1):
            store=True
            items=[]
            for j in range(64):
                data,saved=run(cache,c,j,plans[c],targets,checks,fresh,pairs,context,cond,store,
                               method,arms,reference,factor,threshold,starter,adjust)
                items.append(data)
                store=store and not saved
                if j%16==15:
                    print('progress',c,cond,j+1,round(time.time()-begin,1),flush=True)
            assert not store
            results.append({k:np.stack([r[k] for r in items]) for k in items[0]})
        write_group(c,order=cache.order,**{k:np.stack([r[k] for r in results]) for k in results[0]})
    additional={} if adjust is None else dict(offset_slots=adjust.slots.tolist())
    size=len(arms)-2-int(threshold)-len(additional.get('offset_slots',[]))
    done(begin,train_gt=False,arms=arms,slots=list(range(1,size)),streams=128,inputs=job,**additional,
         writes_at=6,horizons=[0,1,2],mismatch=bad.tolist())


if __name__=='__main__':
    main()
