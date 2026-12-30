"""Localize a verified command contrast on the unassisted student's own response."""
from io328 import *
if __name__=='__main__':import devices
import copy,math,random
from collections import Counter
from statistics import mean
import torch
from learn import Learner,publish,MAX_KL
from distill import start,rows_from,divergence
from prior import PENALTY,LR,BATCH,STEPS,protect
from pairing import enough

BETA=12.
MAX_POS=8

def infer(p,hi,lo,y,prev):
    """Rows are log probabilities. d_t uses tokens strictly before t, never the current token."""
    ratios=hi-lo
    obs=ratios.gather(1,y.view(-1,1)).squeeze(1)
    trail=torch.cat([prev.reshape(1),prev+torch.cumsum(obs,0)])
    u=torch.sigmoid(ratios+trail[:-1,None])
    prob=p.exp()
    avg=(prob*u).sum(1)
    var=(prob*(u-avg[:,None]).square()).sum(1)
    return trail[-1],trail[:-1],var

def tilt(p,hi,lo,d,delta):
    u=torch.sigmoid(hi-lo+d[:,None])
    return torch.log_softmax(p+(BETA*delta)*u,dim=1)

def difference(source,target,w):
    return ((source.exp()*(source-target)).sum(1)*w).sum()

@torch.no_grad()
def encode(model,s):
    h=[model.hidden(s,k) for k in ('p','hi','lo')]
    ids=torch.tensor(s['y'],device=model.device)
    assert all(len(v)==len(ids) for v in h) and s['delta']>=1/24-1e-8
    prev=torch.zeros((),device=model.device)
    trail=[];variances=[]
    for i in range(0,len(ids),32):
        sl=slice(i,i+32)
        prev,a,v=infer(*(model.logp(t[sl]) for t in h),ids[sl],prev)
        trail.append(a)
        variances.append(v)
    var=torch.cat(variances)
    assert torch.isfinite(var).all() and torch.isfinite(prev)
    ix=torch.argsort(var,descending=True,stable=True)[:MAX_POS]
    ix=ix[var[ix]>1.e-12]
    if not len(ix):return
    d=torch.cat(trail)[ix]
    p,hi,lo=[model.logp(t.index_select(0,ix)) for t in h]
    dest=tilt(p,hi,lo,d,s['delta'])
    w=var[ix]/var[ix].sum()
    assert torch.allclose(dest.exp().sum(1),torch.ones_like(w),atol=1e-5)
    stats=dict(idx=s['idx'],q=s['q'],positions=len(ix),before_action=int((ix<s['pre']).sum()),
        preweight=float(w[ix<s['pre']].sum()),peak=float(var.max()),posterior_end=float(torch.sigmoid(prev)),
        delta=s['delta'],F=float(difference(hi,p,w)),P=float(difference(dest,p,w)))
    return dict(s=s,ids=ix.cpu(),weights=w.cpu(),F=hi.cpu(),P=dest.cpu(),stats=stats)

def batches(rows):
    by={}
    for i,x in enumerate(rows):
        by.setdefault(x['s']['q'],[]).append(i)
    rng=random.Random(34541)
    parents=[];pending={k:[] for k in by}
    for _ in range(STEPS):
        batch=[]
        for j in range(BATCH):
            if not parents:
                parents=sorted(by);rng.shuffle(parents)
            q=parents.pop()
            if not pending[q]:
                pending[q]=list(by[q]);rng.shuffle(pending[q])
            batch.append(pending[q].pop())
        yield batch

def loss(model,x,name,scale):
    h=model.hidden(x['s'],'p')
    loc=x['ids'].to(h.device)
    logp=model.logp(h.index_select(0,loc))
    value=difference(x[name].to(h.device),logp,x['weights'].to(h.device))
    if not torch.isfinite(value) or value.detach() < -1.e-4:raise FloatingPointError('invalid transfer loss')
    if scale:(value*scale).backward()
    return float(value.detach())

@torch.no_grad()
def diagnostic(model,rows,name):
    group={}
    for x in rows:
        group.setdefault(x['s']['q'],[]).append(loss(model,x,name,0.))
    return mean(mean(v) for v in group.values())

def fit(model,name,rows,anchors):
    t=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    origin=start(model,weights('n4'))
    ref=model.probe(anchors)
    opt=torch.optim.AdamW(model.params,lr=LR,weight_decay=0.,foreach=False)
    before=diagnostic(model,rows,name)
    trail=[];rejects=[];seen=Counter()
    rate=LR
    for step,ids in enumerate(batches(rows)):
        opt.zero_grad(set_to_none=True)
        batch=math.fsum(loss(model,rows[i],name,1./BATCH) for i in ids)/BATCH
        for j in range((step%4)*4,(step%4+1)*4):
            protect(model,anchors[j],ref[j],PENALTY/4)
        norm=float(torch.nn.utils.clip_grad_norm_(model.params,1.,error_if_nonfinite=True))
        if norm==0:break
        params=[p.detach().clone() for p in model.params]
        old=copy.deepcopy(opt.state_dict())
        g=[p.grad.clone() for p in model.params]
        kept=False
        for trial in range(3):
            if rate<LR/16:break
            opt.param_groups[0]['lr']=rate
            for p,u in zip(model.params,g,strict=True):p.grad=u.clone()
            opt.step()
            if not all(torch.isfinite(p).all() for p in model.params):raise FloatingPointError('weights')
            kl=divergence(model,anchors,ref)
            if kl<=MAX_KL:
                trail.append(dict(step=step+1,rate=rate,kl=kl,batch=batch,norm=norm))
                seen.update(ids)
                kept=True
                break
            rejects.append(dict(step=step+1,rate=rate,kl=kl))
            with torch.no_grad():
                for p,x in zip(model.params,params,strict=True):p.copy_(x)
            opt.load_state_dict(copy.deepcopy(old))
            rate*=.5
        if not kept:break
        if step%8==7 or step==0:log('fit',name,step+1,round(batch,6),round(kl,6),rate)
    opt.zero_grad(set_to_none=True)
    end=divergence(model,anchors,ref)
    assert end<=MAX_KL
    after=diagnostic(model,rows,name)
    state=model.snapshot()
    changed=sum(not torch.equal(a.bfloat16(),origin['params'][k].bfloat16()) for k,a in state.items())
    stats=dict(updates=len(trail),before=before,after=after,old_kl=end,changes=changed,
        history=trail,rejected=rejects,examples=len(seen),presentations=sum(seen.values()),
        positions=sum(seen[i]*len(x['ids']) for i,x in enumerate(rows)),
        seconds=time.monotonic()-t,reserved_mib=round(torch.cuda.max_memory_reserved()/1048576))
    publish(dict(dst=weights(name)),dict(params=state,optimizer=origin['optimizer']),stats)
    log('fit done',name,len(trail),before,after,end)

def main():
    from transformers import AutoModelForCausalLM
    assert not Path('sealed').exists() and torch.cuda.device_count()==1 and MAX_KL==.02
    assert read(out('decision'))['ready']
    torch.cuda.set_per_process_memory_fraction(.30,0)
    net=AutoModelForCausalLM.from_pretrained('./model',local_files_only=True,
           torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda:0')
    model=Learner(net)
    start(model,weights('n4'))
    anchors=rows_from(out('anchors'))
    assert len(anchors)==16 and STEPS==48 and BATCH==8
    raw=read(out('examples'))
    rows=[x for r in raw if (x:=encode(model,r)) is not None]
    ok=enough([x['s'] for x in rows])
    save(out('encoding'),dict(ready=ok,count=len(rows),stats=[x['stats'] for x in rows]))
    log('eligible',len(rows),'of',len(raw))
    if not ok:return
    for name in ('F','P'):
        if not (Path(weights(name))/'stats.json').is_file():fit(model,name,rows,anchors)

if __name__=='__main__':main()
