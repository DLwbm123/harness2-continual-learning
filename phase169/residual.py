"""Remove the affine response in expert parameter space before estimating an update."""
import torch
import numpy as np
import time
from runner import (m,setup,inputs,sequence,Censored,tr,est,ROOT,HERE,done,write_group,predict)
from runner import ARMS as FIRST

ARMS=FIRST+list('EIRCH')
SLOTS=list(range(1,9))+[12,13,14]


def design(cache,frame,idx):
    a,b=frame[0]
    x,main,skip=cache.batch(idx)
    low=torch.einsum('eni,eri->ner',x,a[0])
    edit=torch.einsum('ner,ehr->nh',low,b[0])
    rms=((main+edit+skip).double().square().mean(1)+1.e-6).sqrt()
    X=x.transpose(0,1).reshape(len(idx),-1).double()/rms[:,None]
    z=cache.score((a,b),(x,main,skip))[0].double()
    return X,z


class Projector:
    def __init__(self,cache,frame,idx):
        self.cache=cache
        self.frame=frame
        base,origin,delta,self.c=frame
        X,z=design(cache,frame,idx)
        U=torch.stack((X.mean(0),X.T@(z-z.mean())/len(z)),1)
        Q=torch.linalg.svd(U,full_matrices=False)
        self.Q=Q.U[:,Q.S>Q.S.max()*1.e-10]
        self.v=torch.zeros((16,8,768),dtype=torch.float64,device='cuda')
        slots=torch.arange(16,device='cuda')
        self.v[slots,slots%8]=delta.reshape(16,768)
        raw=self.v.reshape(16,-1)
        self.clean=raw-(raw@self.Q)@self.Q.T
        self.norms=torch.stack([raw.norm(),self.clean.norm()])
        assert self.norms[1]<=self.norms[0]+1.e-9
        assert (self.clean@U).abs().max()<1.e-8

    def view(self,idx):
        x,z=design(self.cache,self.frame,idx)
        return z,x@self.clean.T

    def pair(self,idx):
        z,g=self.view(idx)
        p=((z[::2]-z[1::2])/2).sigmoid()
        return est.moments((g[::2]-g[1::2])/2,(1-p)/len(p),p*(1-p)/len(p))

    def old(self,probes):
        values=[]
        for idx,obj in probes:
            z,g=self.view(idx)
            mass,risk=obj.posterior(z)
            ok=self.cache.rr[idx,2]<20
            p=z.sigmoid()
            n=risk[ok].sum().clamp_min(1.)
            values.append(est.moments(g[ok],(mass-p*risk)[ok]/n,(risk*p*(1-p))[ok]/n))
        return est.average(values)

    def apply(self,beta):
        w=torch.as_tensor(beta,dtype=self.clean.dtype,device='cuda').reshape(-1)
        return tr.project(self.frame[1]+(w@self.clean).reshape(8,768),self.c)


@torch.no_grad()
def candidates(cache,frames,probes,pairids,weights):
    idx=np.concatenate([i[cache.rr[i,2]<20] for i,_ in probes[:6]])
    fps=[Projector(cache,f,idx) for f in frames]
    last=fps[-1]
    r=last.old(probes[:6])
    t=est.average([a.pair(pairids[j][0]) for j in range(2) for a in fps[j:j+2]])
    beta,stats=est.optimize(t,r)
    pack=[last.apply(b) for b in (weights,np.ones_like(beta),beta)]
    val=est.validate(cache,m.cat([frames[-1][0],*pack]),probes,[b for _,b in pairids])
    affine=est.calibrate(cache,frames[-1][0],pack[2],probes)
    return pack,dict(clean=beta,stability=stats,magnitudes=last.norms.cpu().numpy(),
                     fit=affine,assessment=val)


@torch.no_grad()
def predictions(cache,states,cal,writes,fit,idx):
    first=predict(cache,states,cal,idx)
    out=[]
    b,s,c=fit
    for start in range(0,len(idx),512):
        z=est.score(cache,writes,idx[start:start+512]).cpu().numpy()
        compare=s*z[0]+c
        corrected=z[3]-(compare-z[0])
        assert np.isfinite(z).all() and np.array_equal(z[0]>0,first[1,start:start+512])
        out.append(np.vstack([z[1:4],compare,corrected])>0)
    return np.vstack([first,np.concatenate(out,1)])


def run(cache,c,j,plans,targets,checks,fresh,pairs,cond,save):
    active,counts,paths,frames,post=sequence(cache,c,j,plans,targets,cond==0)
    order=cache.order[j]
    probes=[(plans[t][1][0],checks[t]) for t in order]
    pairids=[pairs[int(cache.rr[plans[t][0][0][0],5])] for t in order[-2:]]
    legacy,info=tr.decide(cache,paths,probes)
    writable,details=est.decide(cache,frames,probes,pairids,legacy)
    extra,new=candidates(cache,frames,probes,pairids,details['weights'][1])
    states=(paths[0],m.cat(writable))
    # Keep the same parallel batch size as the original projection check.
    writes=m.cat([writable[0],*extra]*2)
    def evaluate(idx):
        return predictions(cache,states,details['affine'],writes,new['fit'],idx)
    old=np.concatenate([q[2] for q in plans])
    final=evaluate(old)
    transfer=np.stack([evaluate(v) for v in fresh],1)
    seen=[]
    for t,plan in enumerate(plans):
        if t==order[-1]:
            seen.append(final[:,cache.rr[old,1]==t])
        else:
            seen.append(np.tile(post[t],(len(ARMS),1)))
    if not counts.any():
        for a in (final,transfer):
            assert (a[1:]==a[1]).all()
    stored=save and bool(new['clean'].max()>0)
    if stored or j==0:
        torch.save((torch.as_tensor(active),*(v.cpu().clone() for v in m.cat([*writable,*extra]))),
                   HERE/f'w{cond}_{c}_{j}.pt')
    return dict(counts=counts,final=final,post=np.concatenate(seen,1),transfer=transfer,
                stored=np.asarray(stored or j==0),old_keep=info['keep'],**details,**new),stored


def main(job=173,twice=True):
    start=time.time()
    cache,groups,plans=setup()
    pairs,fresh,bad=inputs(cache,plans,job,twice)
    for c,group in enumerate(groups):
        targets=[Censored(q[0]) for q in group]
        checks=[Censored(q[2]) for q in group]
        final=[]
        for cond in range(2):
            records=[]
            save=True
            for j in range(64):
                pack,stored=run(cache,c,j,plans[c],targets,checks,fresh,pairs,cond,save)
                records.append(pack)
                save=save and not stored
                if j%16==15:
                    print('progress',c,cond,j+1,round(time.time()-start,1),flush=True)
            final.append({k:np.stack([r[k] for r in records]) for k in records[0]})
        write_group(c,order=cache.order,**{k:np.stack([r[k] for r in final]) for k in final[0]})
    done(start,train_gt=False,arms=ARMS,slots=SLOTS,streams=128,inputs=job,mismatch=bad.tolist())


if __name__=='__main__':
    main()
