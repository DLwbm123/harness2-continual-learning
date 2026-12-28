"""Exact first derivative of the single-step frozen-reference preference objective."""
from collections import Counter
from math import isfinite,log,fsum
import os
import torch

LAMBDA=.1

def dot(xs,ys):
    return fsum(float((a*b).sum()) for a,b in zip(xs,ys,strict=True))

def norm(v):
    return dot(v,v)**.5

def command_logits(m,forward,context,suffix):
    ids=context+suffix
    assert context and suffix and len(ids)<=6144
    logits,y=forward(m,[dict(ids=ids,start=len(context),raw=[0.]*len(suffix))])
    assert len(y)==len(suffix)
    return logits.log_softmax(-1)[torch.arange(len(y),device=y.device),y].mean()

def score(m,forward,batch,backward=False):
    # At precisely the reference point the pair derivative is (-1/2,+1/2).
    # Each suffix graph is discarded before the next. Recompute the forward at the same parameters.
    n=Counter(p['scene'] for p in batch)
    assert len(n)<=2 and all(v<=16 for v in n.values())
    values=[]
    for p in batch:
        positive,negative=p['cmd']
        assert positive!=negative
        w=.5/n[p['scene']]
        out=[]
        for seq,sgn in ((positive,-1.),(negative,1.)):
            v=command_logits(m,forward,p['prefix'],seq)
            assert torch.isfinite(v)
            out.append(float(v.detach()))
            if backward:(sgn*.5*w*v).backward()
            del v
        values.append((w,out[0]-out[1]))
    return values

def derivative(m):
    return [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in m.params]

def need_check(stage):
    if stage==0:return True
    from common import OUT,tag,load
    slot=os.environ['SLOT']
    return not any(load(OUT/(tag(slot,i)+'.update')).get('used',0)>0 for i in range(stage))

def blend(m,batch,stage,forward):
    rl=derivative(m)
    size=norm(rl)
    assert 0<size and isfinite(size)
    metrics=dict(rl_norm=size,pair_norm=0.,pair_weighted_norm=0.,cosine=None)
    if not batch:return dict(stats=metrics,batch=[])
    for p in m.params:p.grad=None
    before=score(m,forward,batch,True)
    grad=derivative(m)
    n=norm(grad)
    assert n>0. and isfinite(n)
    metrics.update(pair_norm=n,pair_weighted_norm=LAMBDA*n,cosine=dot(rl,grad)/(size*n),
                   loss0=log(2)*fsum(w for w,v in before),sequences=2*len(batch),
                   command_tokens=sum(len(v) for p in batch for v in p['cmd']),
                   context_tokens=sum(2*len(p['prefix']) for p in batch),
                   before=fsum(w*v for w,v in before))
    if need_check(stage):
        # Separate temporary readout only. The optimizer has no state yet.
        m.net.eval()
        with torch.no_grad():
            saved=[p.detach().clone() for p in m.params]
            try:
                for p,g in zip(m.params,grad,strict=True):p.add_(g,alpha=-.01/n)
                after_step=score(m,forward,batch)
                metrics['probe_gain']=fsum(w*v for w,v in after_step)-metrics['before']
            finally:
                for p,old in zip(m.params,saved,strict=True):
                    p.copy_(old)
                    assert torch.equal(p,old)
        m.net.train()
    for p,g,r in zip(m.params,grad,rl,strict=True):p.grad=r+LAMBDA*g
    metrics['sign_flips']=sum(int((r*p.grad<0).sum()) for r,p in zip(rl,m.params,strict=True))
    return dict(stats=metrics,batch=batch,gradient=grad,before=before,rl=rl)

@torch.no_grad()
def after(m,addition,forward,start,current):
    if not addition['batch']:return
    values=score(m,forward,addition['batch'])
    diffs=[]
    for (w,v),(u,b) in zip(values,addition['before'],strict=True):
        assert w==u and isfinite(v)
        diffs.append(v-b)
    stats=addition['stats']
    stats.update(after=fsum(w*v for w,v in values),better=sum(v>1.e-7 for v in diffs),
                 worse=sum(v< -1.e-7 for v in diffs),
                 directional=-dot([b-a for a,b in zip(start,current,strict=True)],addition['gradient']))
    stats['margin_change']=stats['after']-stats['before']
    # With a fresh AdamW and no decay, the first step is -lr * g / (abs(g)+eps).
    # Hold the accepted shrinkage fixed. This is a local diagnostic, never a second fitted policy.
    tensors=0
    sq=0.
    for p,a,r in zip(current,start,addition['rl'],strict=True):
        g=r*min(1.,1./(stats['rl_norm']+1.e-6))
        candidate=a-.0003*g/(g.abs()+1.e-8)
        shadow=a+addition['scale']*(candidate-a)
        tensors+=int(not torch.equal(p.bfloat16(),shadow.bfloat16()))
        sq+=float((p-shadow).square().sum())
    stats.update(shadow_change=sq**.5,shadow_changed_tensors=tensors)
