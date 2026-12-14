"""Training-only delayed consolidation with matched direction controls."""
from pathlib import Path
import copy
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'trial153'))
from shared import HERE,ROOT,m,prior,margins,setup,done,write_group,probe_metrics,fit_trace
from timing import squared_delta

STD=['A','B','C','D','T','M','U0','U1','U2','U3','J']
SMALL=['a','b','d','j']
SEEDS=range(15300,15304)


def split_probe(probe):
    idx,p=probe
    a=copy.copy(p)
    b=copy.copy(p)
    a.probe_weight=2*p.probe_weight*(p.rr[:,2]<20)
    b.probe_weight=2*p.probe_weight*(p.rr[:,2]>=20)
    for q in (a,b):
        assert np.isclose(q.probe_weight.sum(),1)
    assert not (a.probe_weight*b.probe_weight).any()
    return (idx,a),(idx,b)


class Window(prior.Pending):
    def __init__(self,cache,plain,taught,t):
        super().__init__(cache,plain,taught,t)
        self.split_changes=[]

    def advance_split(self,t,plan,left):
        early=prior.contrasts(self.cache,self.state,[left])[0]
        self.advance(t,plan)
        late=prior.contrasts(self.cache,self.state,[left])[0]
        self.split_changes.append(late-np.maximum(early,0))

    def split_choice(self,probes):
        r=prior.contrasts(self.cache,self.state,probes[:-2]).mean(0).reshape(m.E,2)
        p=np.mean(self.split_changes,0).reshape(m.E,2)
        _,s,v,_=self.dirs
        idx=np.concatenate([a[q.rr[:,2]<20] for a,q in probes[-2:]])
        f=torch.einsum('eni,eki->enk',self.cache.x[:,idx],prior.tensor(v))
        power=f.double().square().mean(1).cpu().numpy()*s[:,:2]**2
        valid=(power>0)&(s[:,:2]>1.e-10)&(r>=0)&(p>1.e-8)
        k=np.full(m.E,-1,dtype=int)
        for e in range(m.E):
            if valid[e].any():
                k[e]=max(np.flatnonzero(valid[e]),key=lambda h:(r[e,h]+p[e,h],power[e,h]))
        return k


def accept(cache,plain,candidate,probes):
    idx=np.concatenate([a for a,q in probes])
    z=margins(cache,m.cat([plain,candidate]),idx)
    chunks=np.split(z,np.cumsum([len(a) for a,p in probes])[:-1],1)
    loss=np.stack([probe_metrics(x,p)[:,:2] for x,(_,p) in zip(chunks,probes)])
    benefit=loss[:,0]-loss[:,1]
    gain=np.stack([benefit[:-2].mean(0),benefit[-2:].mean(0)])
    b,h=gain.T
    ok=(h.min()>=-1.e-10 and h.max()>1.e-10) or (
        np.abs(h).max()<=1.e-10 and b.min()>=-1.e-10 and b.max()>1.e-8)
    return ok,gain


def assignments(keep,dirs,c,j,s):
    sigma=dirs[1]
    first=np.where(keep<0,-1,0)
    yield 'C',np.where(sigma[:,0]>1.e-10,0,-1),dirs
    yield 'D',keep,dirs
    yield 'T',first,dirs
    for a in range(5):
        take=first
        if a:
            rng=np.random.default_rng([SEEDS[a-1],c,j,s])
            k=rng.integers(2,size=m.E)
            k=np.where(sigma[np.arange(m.E),k]>1.e-10,k,0)
            take=np.where(keep<0,-1,k)
        e=np.flatnonzero(keep>=0)
        selected=sigma.copy()
        selected[e,take[e]]=sigma[e,keep[e]]
        assert (selected[e,take[e]]>1.e-10).all()
        yield ('M' if not a else 'U'+str(a-1)),take,(dirs[0],selected,dirs[2],dirs[3])


def run(cache,plans,c,j,arms,shared):
    order=cache.order[j]
    seq=[plans[t] for t in order]
    left,right=zip(*(split_probe(x[1]) for x in seq))
    active=cache.choose(seq[0][0][0])
    states=[m.initial()]*len(arms)
    pending={}
    take=np.full((2,len(arms),m.E),-1)
    proposed=np.full((2,m.E),-1)
    gate=np.zeros((2,2,2))
    delta=np.zeros((2,len(arms),3))
    dose=np.zeros((2,len(arms)))
    post=[None]*8
    counts=np.zeros(2,int)
    low=arms==SMALL
    for t,(ordinary,_,test) in enumerate(seq):
        for q in pending.values():
            q.advance_split(t,seq[t],left[t])
        if t<4:
            states=[cache.train(states[0],ordinary)]*len(arms)
        elif t<6:
            s=t-4
            lesson,counts[s]=prior.lesson(cache,ordinary,c,j,s)
            plain=cache.train(states[0],ordinary)
            if counts[s]:
                guide=cache.train(states[0],lesson)
                pending[s]=Window(cache,plain,guide,t)
            taught=(guide if counts[s] else plain) if states[1] is states[0] else cache.train(states[1],lesson)
            states=[plain,taught]+[plain]*(len(arms)-2)
        else:
            s=t-6
            updates={}
            for k,st in enumerate(states):
                if id(st) not in updates:
                    updates[id(st)]=cache.train(st,ordinary)
                states[k]=updates[id(st)]
            if s in pending:
                q=pending.pop(s)
                keep,_=q.screen([v[1] for v in seq[:t+1]])
                proposed[s]=q.split_choice(left[:t+1])
                trial=m.merge(states[-1],q.dirs,proposed[s])
                ok,gate[s]=accept(cache,states[-1],trial,right[:t+1])
                accepted=proposed[s] if ok else np.full(m.E,-1)
                edits=[('d',keep,q.dirs)] if low else list(assignments(keep,q.dirs,c,j,s))
                edits.append((arms[-1],accepted,q.dirs))
                ii=np.concatenate([v[1][0] for v in seq[:t+1]])
                for name,pick,dirs in edits:
                    k=arms.index(name)
                    take[s,k]=pick
                    ix=np.flatnonzero(pick>=0)
                    if not len(ix):
                        continue
                    dose[s,k]=np.linalg.norm(dirs[1][ix,pick[ix]])
                    new=trial if name==arms[-1] else m.merge(states[k],dirs,pick)
                    pair=m.cat([states[k],new])
                    z=margins(cache,pair,ii)
                    delta[s,k]=squared_delta(pair)[1],np.mean((z[0]-z[1])**2),np.mean((z[0]>0)!=(z[1]>0))
                    states[k]=new
        post[order[t]]=cache.predict(m.cat(states),test)
    assert not pending
    full=m.cat(states)
    final=cache.predict(full,np.concatenate([q[2] for q in plans]))
    assert np.array_equal(np.split(final,np.cumsum([len(q[2]) for q in plans])[:-1],1)[order[-1]],post[order[-1]])
    if not low:
        assert np.allclose(dose[:,3:4],dose[:,5:10])
        assert (np.equal(take[:,3:4]>=0,take[:,4:10]>=0)).all()
    if j<16 and not j%2:
        torch.save((torch.as_tensor(active),*(v.cpu() for v in full)),HERE/f'endpoint{c}_{j}_{len(arms)}.pt')
    return dict(take=take,proposed=proposed,gate=gate,delta=delta,dose=dose,post=np.concatenate(post,1),
                final=final,counts=counts,transfer=cache.predict(full,shared))


def main():
    start=time.time()
    cache,_,groups=setup()
    shared=np.flatnonzero(cache.rr[:,0]==-1)
    normal=cache.train
    for c,plans in enumerate(groups):
        out={}
        for arms,prefix in [(STD,'orig_'),(SMALL,'small_')]:
            cache.train=normal if arms==STD else lambda x,y:fit_trace(cache,x,y,.0005)[0][-1]
            group=[]
            for j in range(64):
                group.append(run(cache,plans,c,j,arms,shared))
                if j%8==0 or j==63:
                    print('progress',c,len(arms),j+1,round(time.time()-start,1),flush=True)
            for k in group[0]:
                out[prefix+k]=np.stack([x[k] for x in group])
        write_group(c,order=cache.order,**out)
    done(start,arms=STD+SMALL,streams=128,train_gt=False)


if __name__=='__main__':
    main()
