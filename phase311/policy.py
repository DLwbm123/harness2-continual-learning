"""Online policy updates with a bounded response on sampled unassisted decisions."""
import math
import numpy as np
import torch
from torch import nn
from agent import Agent as Core, T
from events import Bank,credits

class Agent(Core):
    def reset(self):
        super().reset()
        self.opt.param_groups[0]['lr']=3e-4

    @torch.no_grad()
    def sample(self,states,bank,arm,train):
        if not train:
            return super().sample(states,None,'none',False)
        self.arm=arm
        sizes=torch.tensor([len(s['menu']) for s in states],device=self.head.device)
        rows=[self.encode(s,None) for s in states]
        h=self.forward(rows)
        raw=self.logits(h,sizes,0.,T)
        X,z=bank.encode(states,arm,len(self.chars))
        offset=torch.as_tensor(z,device=h.device)
        logits=raw+offset
        logp=logits.log_softmax(1)
        prob=logp.exp()
        u=torch.tensor([s['rng'].random() for s in states],device=h.device)
        a=torch.minimum((prob.cumsum(1)<=u[:,None]).sum(1),sizes-1)
        picked=logp.gather(1,a[:,None]).flatten()
        obs=np.array([s['value'] for s in states])
        idx=a.tolist()
        centered=X[np.arange(len(idx)),idx]-np.einsum('bi,bij->bj',prob.cpu().numpy(),X)
        changed=(logits.argmax(1)!=raw.argmax(1)).sum()
        return idx,(rows,sizes,offset,a,picked,raw.log_softmax(1),obs,centered,changed)

    @torch.no_grad()
    def response(self,batches):
        # No prior, even in the treated half. Follow visited prefixes, not audit questions.
        K=len(batches)
        div=0.
        flips=0
        count=0
        for k in sorted({0,K//3,2*K//3}):
            _,b=batches[k]
            rows,sizes,old=b[0],b[1],b[5]
            new=self.logits(self.forward(rows),sizes,0.,T).log_softmax(1)
            ok=sizes>1
            diff=torch.where(torch.isfinite(old),old-new,0.)
            div+=(old.exp()*diff).sum(1)[ok].sum().item()
            flips+=int(((old.argmax(1)!=new.argmax(1)) & ok).sum())
            count+=int(ok.sum())
        assert count>0 and math.isfinite(div)
        return max(0.,div/count),flips,count

    @torch.no_grad()
    def adapt(self,batches):
        g=self.opt.param_groups[0]
        rate=g['lr']
        previous=[p.detach().clone() for p in self.params]
        self.opt.step()
        kl,flips,size=self.response(batches)
        backoffs=0
        eff=rate
        while kl>.02 and backoffs<4:
            scale=min(.5,math.sqrt(.002/kl))
            for p,q in zip(self.params,previous):
                p.copy_(q+scale*(p-q))
            backoffs+=1
            eff*=scale
            kl,flips,size=self.response(batches)
        if kl>.02:raise RuntimeError('response guard')
        ratio=max(.65,min(1.6,math.sqrt(.002/max(kl,1e-8))))
        g['lr']=max(3e-5,min(1.5e-3,eff*ratio))
        return dict(step_kl=kl,step_flips=flips,step_probes=size,backoffs=backoffs,
                    lr=rate,effective_lr=eff,next_lr=g['lr'])

    def update(self,batches,returns,group,bank):
        assert group==4
        dense,teach,alive,future=credits(batches,returns)
        seen=bank.collect(batches,teach)
        final=np.array(returns).reshape(-1,group)
        different=final.std(1)>1e-5
        num_tasks=len(final)
        final_adv=(final-final.mean(1,keepdims=True))/np.maximum(1e-5,final.std(1,keepdims=True))
        terminal=final_adv.reshape(1,-1)*alive
        adv=(terminal if self.arm=='A' else dense)
        active=int((np.abs(adv.reshape(len(batches),num_tasks,group))>1e-6).any(axis=(0,2)).sum())
        n=int(alive.sum())
        row=dict(active=active,final_active=int(different.sum()),decisions=n,bank_groups=seen,
                 with_guide=float(final[:,2:].mean()),without_guide=float(final[:,:2].mean()),
                 optimistic_tail=int(((adv>1e-6) & (future<=1e-12) & alive).sum()),
                 positive_weight=int(((adv>1e-6)&alive).sum()),bank_size=bank.count,
                 nonzero=int(((np.abs(adv)>1e-6)&alive).sum()))
        self.opt.zero_grad(set_to_none=True)
        if active==0:
            return dict(**row,norm=0.,max_error=0.,step_kl=0.,step_probes=0,
                        step_flips=0,backoffs=0,lr=0.,effective_lr=0.,next_lr=self.opt.param_groups[0]['lr'])
        check=0.
        for time,(ids,b) in enumerate(batches):
            rows,sizes,offset,act,old=b[:5]
            w=adv[time,ids]
            if not np.any(w):continue
            aa=torch.as_tensor(w,device=old.device,dtype=torch.float32)
            logits=self.logits(self.forward(rows),sizes,0.,T)+offset
            cur=logits.log_softmax(1).gather(1,act[:,None]).flatten()
            difference=(cur.detach()-old).abs().max().item()
            if not math.isfinite(difference) or difference>.002:
                raise RuntimeError(f'policy mismatch {difference}')
            check=max(check,difference)
            (-(cur*aa).sum()/n).backward()
        norm=nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True).item()
        if norm==0.:raise RuntimeError('no gradient after active batch')
        response=self.adapt(batches)
        self.opt.zero_grad(set_to_none=True)
        return dict(**row,norm=norm,max_error=check,**response)
