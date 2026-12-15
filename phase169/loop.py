"""Shared matched training and evaluation for the evidence reconstruction study."""
import numpy as np
import time
import torch
from runner import (m,setup,inputs,sequence,extend,Censored,tr,est,ROOT,HERE,done,write_group)
from redirect import propose
import exact

ARMS=list('OPFSGDLTUXWAN')


def append_context(cache):
    idx,_=extend(cache,177,'context')
    rr=cache.rr[idx]
    return {spec:idx[(rr[:,1]==spec)&(rr[:,3]==0)] for spec in np.unique(rr[:,1])}


@torch.no_grad()
def deploy(cache,raw,writable,idx,affine,reference=6,threshold=False,correction=None):
    _,s,c=affine
    batches=[]
    for i in range(0,len(writable),8):
        pack=writable[i:i+8]
        batches.append((m.cat(pack+[pack[0]]*(8-len(pack))),len(pack)))
    result=[]
    for i in range(0,len(idx),512):
        pos=idx[i:i+512]
        score=exact.score if cache.rr[pos[0],0]==-5 else est.score
        z=torch.cat([score(cache,raw,pos)]+[score(cache,b,pos)[:k] for b,k in batches]).cpu().numpy()
        assert np.isfinite(z).all()
        matched=s*z[1]+c
        extra=z[reference]-(matched-z[1])
        combined=[z,matched,extra]
        if threshold:
            combined.append(z[reference]-c)
        if correction is not None:
            which,offset=correction
            combined.append(z[which]-offset[:,None])
        result.append(np.vstack(combined)>0)
    return np.concatenate(result,1)


def make(cache,c,j,plans,targets,checks,fresh,pairs,context,cond,save,method,arms):
    active,counts,paths,frames,post=sequence(cache,c,j,plans,targets,cond==0)
    order=cache.order[j]
    probes=[(plans[t][1][0],checks[t]) for t in order]
    specs=[cache.rr[plans[t][0][0][0],5] for t in order[-2:]]
    pairids=[pairs[k] for k in specs]
    ctx=[context[k] for k in specs]
    legacy,info=tr.decide(cache,paths,probes)
    prev,details=est.decide(cache,frames,probes,pairids,legacy)
    extra,new=method(cache,frames,probes,pairids,ctx)
    writes=prev[:4]+[prev[6]]+extra
    assert len(writes)==len(arms)-3
    def evaluate(idx):
        return deploy(cache,paths[0],writes,idx,new['affine'])
    old=np.concatenate([q[2] for q in plans])
    final=evaluate(old)
    transfer=np.stack([evaluate(v) for v in fresh],1)
    seen=[final[:,cache.rr[old,1]==t] if t==order[-1]
          else np.tile(post[t],(len(arms),1)) for t in range(8)]
    if not counts.any():
        for a in (final,transfer):
            assert (a[1:]==a[1]).all()
    stored=save and float(new['length'][0])>0
    if stored or j==0:
        torch.save((torch.as_tensor(active),*(v.cpu().clone() for v in m.cat(writes))),HERE/f'w{cond}_{c}_{j}.pt')
    return dict(counts=counts,final=final,post=np.concatenate(seen,1),transfer=transfer,
                stored=np.asarray(stored or j==0),old_keep=info['keep'],**new),stored


def main(job=177,method=propose,arms=ARMS):
    start=time.time()
    cache,groups,plans=setup()
    context=append_context(cache)
    pairs,fresh,bad=inputs(cache,plans,job,True,replay=exact.replay)
    for c,group in enumerate(groups):
        targets=[Censored(q[0]) for q in group]
        checks=[Censored(q[2]) for q in group]
        final=[]
        for cond in range(2):
            records=[]
            save=True
            for j in range(64):
                out,stored=make(cache,c,j,plans[c],targets,checks,fresh,pairs,context,cond,save,method,arms)
                records.append(out)
                save=save and not stored
                if j%16==15:
                    print('progress',c,cond,j+1,round(time.time()-start,1),flush=True)
            final.append({k:np.stack([r[k] for r in records]) for k in records[0]})
        write_group(c,order=cache.order,**{k:np.stack([r[k] for r in final]) for k in final[0]})
    done(start,train_gt=False,arms=arms,slots=list(range(1,len(arms)-2)),streams=128,inputs=job,mismatch=bad.tolist())


if __name__=='__main__':
    main()
