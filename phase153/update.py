"""Same fit/probe/teaching protocol. Learn from compatible first-event sets."""
from pathlib import Path
import time
import sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'trial153'))
from shared import HERE,ROOT,m,prior,setup,done,write_group,fit_trace,margins
from allowed import Censored
from transport import decide

ARMS=['a','I','T','P','F','K','Q','S','G']


def fit(cache,start,target,obj,lesson=None,lr=.0005,trace=False):
    idx,_,_=target
    if lesson is not None:
        i,y,w=lesson
        assert np.array_equal(i[:len(idx)],idx) and len(i)>len(idx)
        y,w=y[len(idx):],w[len(idx):]
        assert abs(float(w.sum())-.25)<1.e-6
        batch=cache.batch(i)
    else:
        batch=cache.batch(idx)
    a,b=[x.detach().clone().requires_grad_() for x in start]
    opt=torch.optim.AdamW([a,b],lr=lr,weight_decay=.01,foreach=False)
    result=[]
    if trace:
        result.append(start)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        z=cache.score((a,b),batch)[0]
        loss=obj.nll(z[:len(idx)])
        if lesson is not None:
            extra=F.binary_cross_entropy_with_logits(z[len(idx):],y,reduction='none')
            loss=.75*loss+(extra*w).sum()
        assert loss.isfinite()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([a,b],1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        if trace:
            result.append((a.detach().clone(),b.detach().clone()))
    return result if trace else (a.detach(),b.detach())


def steps(cache,plans,targets):
    results=[]
    for (ordinary,_,test),obj in zip(plans,targets):
        cache.choose(ordinary[0])
        arm=[]
        for lr in (.002,.0005):
            states=fit(cache,m.initial(),ordinary,obj,lr=lr,trace=True)
            arm.append(margins(cache,m.cat(states),test))
        results.append(np.stack(arm))
    return np.concatenate(results,-1)


def run(cache,c,j,plans,targets,checks,new,need_accepted,*,original=False,prefix='end'):
    order=cache.order[j]
    seq=[plans[t] for t in order]
    active=cache.choose(seq[0][0][0])
    ref=m.initial()
    paths={0:ref}
    counts=np.zeros(2,int)
    post=[None]*8
    for t,(ordinary,_,test) in enumerate(seq):
        obj=targets[order[t]]
        ref=fit_trace(cache,ref,ordinary,.0005)[0][-1]
        teaching=None
        if 4<=t<=5:
            lesson,counts[t-4]=prior.lesson(cache,ordinary,c,j,t-4)
            if counts[t-4]:
                teaching=lesson
        branches={}
        for k,state in paths.items():
            if original:
                branches[k]=ref if k==0 else fit_trace(cache,state,ordinary,.0005)[0][-1]
            else:
                branches[k]=fit(cache,state,ordinary,obj)
            if teaching is not None:
                branches[k|(1<<(t-4))]=(fit_trace(cache,state,teaching,.0005)[0][-1]
                                        if original else fit(cache,state,ordinary,obj,teaching))
        paths=branches
        before=[ref,paths[0],paths[max(paths)]]
        post[order[t]]=cache.predict(m.cat(before),test)[[0,1,2,1,2,1,1,1,1]]
    candidates,details=decide(cache,paths,[(seq[t][1][0],checks[order[t]]) for t in range(8)])
    uncompressed=m.cat(before)
    compressed=m.cat(candidates)
    def predict(idx):
        return np.concatenate([cache.predict(batch,idx) for batch in (uncompressed,compressed)])
    old=np.concatenate([q[2] for q in plans])
    final=predict(old)
    transfer=predict(new)
    last=cache.rr[old,1]==order[-1]
    assert np.array_equal(post[order[-1]][:3],final[:3,last])
    post[order[-1]]=final[:,last]
    for mat in (final,transfer):
        if not counts.any():
            assert np.array_equal(mat[1],mat[2]) and (mat[3:]==mat[3]).all()
        assert np.array_equal(mat[5],mat[4 if details['keep'][0] else 3])
        assert np.array_equal(mat[8],mat[7 if details['keep'][2] else 3])
        if not details['keep'][1]:
            assert np.array_equal(mat[6],mat[3])
    if j==0 or (need_accepted and details['keep'][2] and details['beta'].max()>0):
        states=tuple(v.cpu().clone() for pair in (uncompressed,compressed) for v in pair)
        torch.save((torch.as_tensor(active),*states),HERE/f'{prefix}{c}_{j}.pt')
    return dict(transfer=transfer,post=np.concatenate(post,1),final=final,counts=counts,**details)


def main():
    start=time.time()
    data=ROOT/'trial162'
    assert (data/'exit1').read_text().strip()=='0' and not (HERE/'train.npz').exists()
    cache,groups,all_plans=setup()
    with np.load(data/'base.npz') as f:
        rr,base=f['rows'],f['margin']>0
    idx=np.arange(len(rr))+len(cache.rr)
    cache.rr=np.concatenate([cache.rr,rr])
    for k,v in zip(('main','skip','ids','z'),m.load(data/'features.pt')):
        setattr(cache,k,torch.cat([getattr(cache,k),v]))
    cache.choose(all_plans[0][0][0][0])
    mismatches=int((cache.predict(m.initial(),idx)[0]!=base).sum())
    assert mismatches<.001*len(idx)
    for c,group in enumerate(groups):
        plans=all_plans[c]
        targets=[Censored(q[0]) for q in group]
        checks=[Censored(q[2]) for q in group]
        support=np.stack([np.bincount(q.allowed.sum(1).cpu().numpy(),minlength=9) for q in targets])
        initial=steps(cache,plans,targets)
        records=[]
        need=True
        for j in range(len(cache.order)):
            r=run(cache,c,j,plans,targets,checks,idx,need)
            records.append(r)
            if r['keep'][2] and r['beta'].max()>0:
                need=False
            if j%8==0 or j==63:
                print('progress',c,j+1,round(time.time()-start,1),flush=True)
        write_group(c,order=cache.order,steps=initial,support=support,
                    **{k:np.stack([r[k] for r in records]) for k in records[0]})
    done(start,train_gt=False,arms=ARMS,mismatch=mismatches,streams=128)


if __name__=='__main__':
    main()
