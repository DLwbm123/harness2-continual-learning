"""Train latest-token increments on calibrated local derivatives. Carry both descendants."""
import sys
import time
import copy
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'trial153'))
from shared import HERE,ROOT,m,prior,done,write_group,fit_trace,probe_metrics
from forward import Runner,proposal_scores
import material

JOBS=tuple(range(0,16,2))
LEVELS=(23,47)


class Local(m.Cache):
    def __init__(self,level):
        folder=ROOT/'trial157'
        assert (folder/'exit1').read_text().strip()=='0'
        with np.load(folder/'index.npz') as z:
            self.rr,self.history,self.order=z['rows'],z['history'],z['order']
        idx,self.ids,self.z,self.baseline,self.g=m.load(folder/f'layer{level}.pt')
        n=len(idx)
        self.loc=np.full(len(self.rr),-1,dtype=np.int64)
        self.loc[idx.cpu().numpy()]=np.arange(n)
        assert np.array_equal(self.order,list(prior.orders()))
        self.active=None

    def choose(self,idx):
        fit=self.loc[idx]
        assert (fit>=0).all() and (self.rr[idx,2]<8).all() and (self.rr[idx,0]>=0).all()
        count=torch.bincount(self.ids[fit].flatten(),minlength=128)
        self.active=torch.argsort(count,stable=True,descending=True)[:m.E]
        assert count[self.active].min()>0
        mapping=torch.full((128,),m.E,dtype=torch.long,device='cuda')
        mapping[self.active]=torch.arange(m.E,device='cuda')
        col=mapping[self.ids]
        row=torch.arange(len(col),device='cuda')[:,None].expand_as(col)
        self.x=torch.zeros((m.E,len(col),m.I),device='cuda')
        used=col<m.E
        self.x[col[used],row[used]]=self.z[used]
        return self.active

    def batch(self,idx):
        i=self.loc[idx]
        assert (i>=0).all()
        return self.x[:,i],self.baseline[i],self.g[i]

    def score(self,state,batch):
        a,b=state
        x,z,g=batch
        low=torch.einsum('eni,beri->bner',x,a)
        shift=torch.bmm(low.flatten(2),b.transpose(2,3).flatten(1,2))
        return z+(shift*g).sum(2)

    def train(self,start,target):
        states,loss=fit_trace(self,start,target,lr=.0005)
        return states[-1],loss[:,0]


def validation(probe):
    idx,p=probe
    q=copy.copy(p)
    q.probe_weight=p.probe_weight*(p.rr[:,2]>=20)*2
    assert np.isclose(q.probe_weight.sum(),1.)
    return idx,q


def decide(cache,runner,layer,paths,keys,probes,questions):
    # Only request the last four dialogues per task. Unused rows have exactly zero weight.
    idx=np.concatenate([a for a,p in probes])
    use=cache.rr[idx,2]>=20
    assert (cache.rr[idx,2]<24).all() and (cache.rr[idx,2]>=16).all()
    texts=[questions[w] for w in idx[use]]
    observed=np.zeros((2,len(idx)))
    estimate=np.zeros_like(observed)
    for k,key in enumerate(keys):
        observed[k,use]=runner.apply(layer,cache.active,paths[key],texts)[0]
        with torch.no_grad():
            estimate[k,use]=cache.score(paths[key],cache.batch(idx[use]))[0].cpu().numpy()
    take,gain=proposal_scores(observed,probes,probe_metrics)
    expect,est=proposal_scores(estimate,probes,probe_metrics)
    diag=np.array([len(texts),np.mean((observed[:,use]>0)!=(estimate[:,use]>0)),
                   np.mean(np.abs(observed[:,use]-estimate[:,use])),expect])
    return take,gain,est,diag


def path(cache,runner,layer,plans,c,j,questions):
    order=cache.order[j]
    seq=[plans[t] for t in order]
    ids=cache.choose(seq[0][0][0])
    traces=[]
    counts=np.zeros(2,int)
    pick=np.zeros(2,int)
    gain=np.zeros((2,2,2))
    est=np.zeros_like(gain)
    diag=np.zeros((2,4))
    mapping=np.zeros((8,3),int)
    losses=np.zeros((8,4,4))
    paths={0:m.initial()}
    taught=0
    delayed=0
    for t,(ordinary,_,_) in enumerate(seq):
        lesson=None
        if t in (4,5):
            s=t-4
            lesson,counts[s]=prior.lesson(cache,ordinary,c,j,s)
            if counts[s]:
                taught|=1<<s
        cur={}
        for key,state in paths.items():
            cur[key],losses[t,key]=cache.train(state,ordinary)
            if lesson is not None and counts[t-4]:
                k=key|(1<<(t-4))
                cur[k],losses[t,k]=cache.train(state,lesson)
        paths=cur
        if t>=6 and counts[t-6]:
            s=t-6
            pair=[delayed,delayed|(1<<s)]
            probes=[validation(z[1]) for z in seq[:t+1]]
            pick[s],gain[s],est[s],diag[s]=decide(cache,runner,layer,paths,pair,probes,questions)
            delayed=pair[pick[s]]
        table={}
        for arm,key in enumerate([0,taught,delayed]):
            if key not in table:
                table[key]=len(traces)
                traces.append(paths[key])
            mapping[t,arm]=table[key]
    assert (mapping[:4]==mapping[:4,:1]).all() and (mapping[:6,2]==mapping[:6,0]).all()
    a,b=m.cat(traces)
    assert a.isfinite().all() and b.isfinite().all() and b.norm()>0
    torch.save((ids.cpu(),a.cpu(),b.cpu(),torch.as_tensor(mapping)),HERE/f'p{layer}_{c}_{j}.pt')
    return dict(mapping=mapping,counts=counts,pick=pick,gain=gain,linear=est,diag=diag,losses=losses)


def main():
    start=time.time()
    assert torch.cuda.device_count()==1
    assert not any((HERE/k).exists() for k in ('train.npz','labels.json','events.npz','local_ids.json'))
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    questions,_=material.material()
    groups=prior.load(ROOT/'trial131',False)
    runner=Runner()
    for c,group in enumerate(groups):
        data=[]
        for layer in LEVELS:
            cache=Local(layer)
            with np.load(HERE/'index.npz') as z:
                assert np.array_equal(z['rows'],cache.rr) and np.array_equal(z['history'],cache.history)
            plans=prior.align(cache,group,c)
            results=[]
            for j in JOBS:
                r=path(cache,runner,layer,plans,c,j,questions)
                print('progress',c,layer,j,r['counts'],r['pick'],round(time.time()-start,1),flush=True)
                results.append(r)
            data.append({k:np.stack([r[k] for r in results]) for k in results[0]})
        out={k:np.stack([v[k] for v in data]) for k in data[0]}
        assert np.array_equal(out['counts'][0],out['counts'][1])
        write_group(c,order=cache.order[list(JOBS)],**out)
    done(start,arms=['U','T','K'],layers=list(LEVELS),train_gt=False,streams=16)
    runner.close()


if __name__=='__main__':
    main()
