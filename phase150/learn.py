"""Causal streams. No feedback from the held-out scoring tasks."""
import time
import json
import sys
import numpy as np
import torch
from model import Cache,E,R,I,H,DATA,HERE,initial,cat,at,difference,merge,shadows

sys.path.insert(0,str(HERE.parent/'trial147'))
from signals import load
from schedule import orders


def tensor(x):
    return torch.as_tensor(x,device='cuda',dtype=torch.float32)


def align(cache,group,c):
    rr=cache.rr
    plans=[]
    for t,(fit,_,probe,test) in enumerate(group):
        def locate(block):
            idx=np.flatnonzero((rr[:,0]==c)&(rr[:,1]==t)&(rr[:,2]>=block.rr[:,2].min())&
                               (rr[:,2]<=block.rr[:,2].max()))
            assert np.array_equal(rr[idx,:6],block.rr[:,:6])
            if block is test:
                assert not hasattr(block,'truth') and (rr[idx,2]>=24).all()
            else:
                assert block.truth is None and (rr[idx,2]<24).all()
            return idx
        wt,y=fit.training(fit.targets(np.zeros((1,16)),'N'))[0]
        target=np.divide(y,wt,out=np.zeros_like(y),where=wt>0).clip(0,1)
        w=wt**2
        probe.prepare_probe(False)
        plans.append(((locate(fit),tensor(target),tensor(w/w.sum())),(locate(probe),probe),locate(test)))
    return plans


def lesson(cache,normal,c,j,s):
    source=cache.history
    rows=source[(source[:,:3]==[c,j,s]).all(1)]
    if not len(rows):
        return normal,0
    n=len(np.unique(rows[:,3]))
    weight=1./rows[:,6]
    assert np.isclose(weight.sum(),n) and (cache.rr[rows[:,4],0]==-4).all() and n in (1,2)
    i,p,w=normal
    return (np.r_[i,rows[:,4]],torch.cat([p,tensor(rows[:,5])]),
            torch.cat([.75*w,tensor(.25*weight/n)])),n


@torch.no_grad()
def contrasts(cache,state,probes):
    # The negative Brier score is defined only on training-time dialogue evidence.
    idx=np.concatenate([x for x,_ in probes])
    assert (cache.rr[idx,0]>=0).all() and (cache.rr[idx,2]//8==2).all()
    x=cache.score(state,cache.batch(idx)).T.double().sigmoid().cpu().numpy()
    return np.stack([p.score(z) for (_,p),z in zip(probes,np.split(x,np.cumsum([len(v) for v,_ in probes])[:-1]))])


class Pending:
    def __init__(self,cache,plain,taught,t):
        self.cache=cache
        self.when=t
        self.dirs=difference(plain,taught)
        self.state=shadows(plain,self.dirs)
        self.plastic=[]

    def advance(self,step,plan):
        assert step==self.when+len(self.plastic)+1
        target,probe,_=plan
        before=contrasts(self.cache,self.state,[probe])[0]
        self.state=self.cache.train(self.state,target)
        after=contrasts(self.cache,self.state,[probe])[0]
        self.plastic.append(after-np.maximum(before,0))

    def screen(self,probes):
        assert len(self.plastic)==2 and len(probes)==self.when+3
        r=contrasts(self.cache,self.state,probes[:self.when+1]).mean(0).reshape(E,2)
        p=np.mean(self.plastic,0).reshape(E,2)
        _,s,v,_=self.dirs
        idx=np.concatenate([x for x,_ in probes[-2:]])
        amp=torch.einsum('eni,eki->enk',self.cache.x[:,idx],tensor(v))
        energy=amp.double().square().mean(1).cpu().numpy()*s[:,:2]**2
        ok=(energy>0)&(s[:,:2]>1.e-10)&(r>=0)&(p>1.e-8)
        take=np.full(E,-1,dtype=int)
        for i in range(E):
            good=np.flatnonzero(ok[i])
            if len(good):
                take[i]=max(good,key=lambda k:(r[i,k]+p[i,k],energy[i,k]))
        return take,np.stack([s[:,:2],energy,r,p,ok.astype(float)],axis=-1)


def run(cache,plans,c,j,shared):
    order=cache.order[j]
    seq=[plans[t] for t in order]
    active=cache.choose(seq[0][0][0])
    states=[initial()]*4
    pending={}
    diag=np.zeros((2,E,2,5))
    keep=np.full((2,E),-1)
    norms=np.zeros((2,3))
    n=np.zeros(2,dtype=int)
    post=[None]*8
    for t,(ordinary,_,test) in enumerate(seq):
        for q in pending.values():
            q.advance(t,seq[t])
        if t<4:
            states=[cache.train(states[0],ordinary)]*4
        elif t<6:
            s=t-4
            taught,n[s]=lesson(cache,ordinary,c,j,s)
            plain=cache.train(states[0],ordinary)
            if n[s]:
                guide=cache.train(states[0],taught)
                pending[s]=q=Pending(cache,plain,guide,t)
                vals=q.dirs[1]
                norms[s]=np.linalg.norm(vals),np.linalg.norm(vals[:,1:]),q.dirs[-1]
            if states[1] is states[0]:
                b=guide if n[s] else plain
            else:
                b=cache.train(states[1],taught)
            states=[plain,b,plain,plain]
        else:
            s=t-6
            done={}
            for k,state in enumerate(states):
                if id(state) not in done:
                    done[id(state)]=cache.train(state,ordinary)
                states[k]=done[id(state)]
            if s in pending:
                q=pending.pop(s)
                keep[s],diag[s]=q.screen([v[1] for v in seq[:t+1]])
                top=np.where(q.dirs[1][:,0]>1.e-10,0,-1)
                states[2]=merge(states[2],q.dirs,top)
                states[3]=merge(states[3],q.dirs,keep[s])
        post[order[t]]=cache.predict(cat(states),test)
    assert not pending
    full=cat(states)
    out={'post':np.concatenate(post,1),'counts':n,'keep':keep,'diag':diag,'norms':norms}
    out['final']=cache.predict(full,np.concatenate([z[2] for z in plans]))
    assert np.array_equal(np.split(out['final'],np.cumsum([len(z[2]) for z in plans])[:-1],axis=1)[order[-1]],post[order[-1]])
    # The deployed forward receives only neutral frozen features, router IDs and parameters.
    test=cache.predict(full,shared)
    sizes=[int((cache.rr[:,0]==k).sum()) for k in (-1,-2,-3)]
    out.update(zip(('transfer','second','first'),np.split(test,np.cumsum(sizes)[:-1],1)))
    if not n.sum():
        assert (test==test[:1]).all() and (out['final']==out['final'][:1]).all()
    if (keep<0).all():
        assert np.array_equal(test[0],test[3]) and np.array_equal(out['final'][0],out['final'][3])
    if j==0:
        # A fixed row for actual online native re-injection after training.
        torch.save((torch.as_tensor(active),*(v.cpu() for v in full)),HERE/f'endpoint{c}.pt')
    return out


def main():
    started=time.time()
    assert not (HERE/'complete.json').exists() and torch.cuda.device_count()==1
    assert not any((HERE/p).exists() for p in ('events.npz','probe.npz','labels.json','local_ids.json'))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    cache=Cache()
    assert np.array_equal(cache.order,list(orders()))
    groups=load(HERE.parent/'trial131',False)
    shared=np.concatenate([np.flatnonzero(cache.rr[:,0]==k) for k in (-1,-2,-3)])
    for c,group in enumerate(groups):
        jobs=align(cache,group,c)
        cache.choose(jobs[0][0][0])
        old=np.concatenate([z[2] for z in jobs])
        zero=initial()
        base=cache.predict(zero,shared)[0]
        old0=cache.predict(zero,old)[0]
        output=[]
        for j in range(64):
            item=run(cache,jobs,c,j,shared)
            output.append(item)
            if j<2 or j%8==7:
                print('progress',c,j+1,'time',round(time.time()-started,1),'peak',torch.cuda.max_memory_allocated(),flush=True)
        results={name:np.stack([d[name] for d in output]) for name in output[0]}
        assert results['counts'].sum()==(97,93)[c]
        assert all(np.isfinite(v).all() for v in results.values())
        assert results['norms'][...,0].max()>0
        np.savez_compressed(HERE/f'out{c}.npz',order=cache.order,base=base,old0=old0,**results)
    info=dict(arms=['A','B','C','D'],streams=128,rank=R,experts=E,parameters=E*R*(I+H),
              peak=torch.cuda.max_memory_allocated(),sealed=time.time(),seconds=time.time()-started)
    (HERE/'complete.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    main()
