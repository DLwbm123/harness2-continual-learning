"""Consolidate two libraries using the same loss and the same old-state constraint."""
from io328 import *
if __name__=='__main__':import devices
import copy,math,random
from collections import Counter
import torch
from learn import Learner,publish,MAX_KL
from distill import start,rows_from,divergence

LR=1e-4
PENALTY=2.
BATCH=8
STEPS=48

def groups(samples):
    by={}
    for i,row in enumerate(samples):
        k=row['q'],row['side']
        by.setdefault(k,[]).append(i)
        assert row['p'] and 0<row['width']<len(row['y'])
    assert sorted(by)==[(k,s) for k in sorted({v[0] for v in by}) for s in (0,1)]
    return by

def schedule(by):
    # Shuffle complete passes over the parent/half cells and cycle through each cell's actions.
    rng=random.Random(34441)
    order=[];queue={k:[] for k in by}
    for _ in range(STEPS):
        batch=[]
        for pos in range(BATCH):
            if not order:
                order=sorted(by);rng.shuffle(order)
            k=order.pop()
            if not queue[k]:
                queue[k]=list(by[k]);rng.shuffle(queue[k])
            batch.append(queue[k].pop())
        yield batch

def loss(model,r,scale):
    h=model.hidden(r,'p')
    y=torch.tensor(r['y'],device=model.device)
    width=r['width']
    assert len(h)==len(y)
    # Each response receives half its mass uniformly, the other half on the command.
    token=torch.full((len(y),),.5/len(y),device=model.device)
    token[-width:]+=.5/width
    val=0.
    with torch.set_grad_enabled(scale>0):
        if scale:dh=torch.empty_like(h)
        for i in range(0,len(y),64):
            sl=slice(i,i+64)
            z=h[sl].detach().requires_grad_(scale>0)
            logp=model.logp(z).gather(1,y[sl,None]).squeeze(1)
            part=-(token[sl]*logp).sum()
            if scale:dh[sl]=torch.autograd.grad(part*scale,z)[0]
            val+=float(part.detach())
        if scale:h.backward(dh)
    if not math.isfinite(val):raise FloatingPointError('nonfinite outcome loss')
    return val

def protect(model,row,reference,scale):
    h=model.hidden(row,'p')
    positions=torch.linspace(0,len(h)-1,steps=min(8,len(h))).long().to(h.device)
    old=reference.to(h.device)
    new=model.logp(h[positions])
    assert old.shape==new.shape
    v=(old.exp()*(old-new)).sum()/len(old)
    if not torch.isfinite(v):raise FloatingPointError('nonfinite old-trace divergence')
    (scale*v).backward()

@torch.no_grad()
def diagnostic(model,rows,by):
    return math.fsum(loss(model,rows[i],0.)/len(v)/len(by) for v in by.values() for i in v)

def fit(model,tag):
    path=Path(weights(tag+'0'))
    raw=read(out('rows'+tag))
    assert all(tag in z['members'] for z in raw)
    by=groups(raw)
    anchors=rows_from(out('anchors'))
    assert len(anchors)==16 and MAX_KL==.02
    t=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    origin=start(model,weights('n4'))
    ref=model.probe(anchors)
    opt=torch.optim.AdamW(model.params,lr=LR,weight_decay=0.,foreach=False)
    before=diagnostic(model,raw,by)
    trail=[];rejections=[];seen=Counter()
    rate=LR
    for step,ids in enumerate(schedule(by)):
        opt.zero_grad(set_to_none=True)
        batch=math.fsum(loss(model,raw[i],1./BATCH) for i in ids)/BATCH
        for k in range((step%4)*4,(step%4+1)*4):
            protect(model,anchors[k],ref[k],PENALTY/4)
        norm=float(torch.nn.utils.clip_grad_norm_(model.params,1.,error_if_nonfinite=True))
        if norm==0:break
        gradients=[p.grad.detach().clone() for p in model.params]
        snapshot=[p.detach().clone() for p in model.params]
        old=copy.deepcopy(opt.state_dict())
        kept=False
        for trial in range(3):
            if rate<LR/16:break
            opt.param_groups[0]['lr']=rate
            for param,g in zip(model.params,gradients,strict=True):param.grad=g.clone()
            opt.step()
            if not all(torch.isfinite(v).all() for v in model.params):
                raise FloatingPointError('nonfinite proposed parameter')
            kl=divergence(model,anchors,ref)
            if kl<=MAX_KL:
                trail.append(dict(step=step+1,rate=rate,loss=batch,kl=kl,norm=norm))
                seen.update(ids)
                kept=True
                break
            rejections.append(dict(step=step+1,rate=rate,kl=kl))
            with torch.no_grad():
                for param,prev in zip(model.params,snapshot,strict=True):param.copy_(prev)
            opt.load_state_dict(copy.deepcopy(old))
            rate/=2
        if not kept:break
        if step%8==7 or step==0:log('fit',tag,step+1,round(batch,5),round(kl,6),rate)
    opt.zero_grad(set_to_none=True)
    params=model.snapshot()
    changed=sum(not torch.equal(p.bfloat16(),origin['params'][k].bfloat16()) for k,p in params.items())
    end=divergence(model,anchors,ref)
    assert end<=MAX_KL
    after=diagnostic(model,raw,by)
    stats=dict(before=before,after=after,final_kl=end,rejected=rejections,updates=len(trail),
        selected=len(seen),presentations=sum(seen.values()),
        presented_tokens=sum(seen[i]*len(x['y']) for i,x in enumerate(raw)),
        presented_commands=sum(seen[i]*x['width'] for i,x in enumerate(raw)),
        changed_tensors=changed,history=trail,seconds=time.monotonic()-t,
        reserved_mib=round(torch.cuda.max_memory_reserved()/1048576))
    # The online optimizer is the one that came with n4, not the temporary AdamW state.
    publish(dict(dst=str(path)),dict(params=params,optimizer=origin['optimizer']),stats)
    log('fit end',tag,len(trail),before,after,end)

def main():
    from transformers import AutoModelForCausalLM
    assert not Path('sealed').exists() and torch.cuda.device_count()==1
    assert all(z['ready'] for z in read(out('corpus'))['arms'].values())
    torch.cuda.set_per_process_memory_fraction(.30,0)
    net=AutoModelForCausalLM.from_pretrained('./model',local_files_only=True,
           torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda:0')
    model=Learner(net)
    for tag in ('C','M'):
        if not (Path(weights(tag+'0'))/'stats.json').exists():fit(model,tag)

if __name__=='__main__':main()
