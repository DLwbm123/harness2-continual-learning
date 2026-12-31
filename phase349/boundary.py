"""One-sided probability protection for an empirical two-command transition."""
import torch

def deficit(ref_log,log):
    # Work in log probabilities and retain precision near a certain command.
    a=ref_log.detach().double().clamp_max(-1.e-7)
    b=log.double().clamp_max(-1.e-7)
    ca=-torch.expm1(a)
    cb=-torch.expm1(b)
    distance=a.exp()*(a-b)+ca*(ca.log()-cb.log())
    return torch.where(b<a,distance.clamp_min(0.),torch.zeros_like(distance))

def loss(reference,current,tag):
    if tag=='U':return deficit(reference,current).mean()
    if tag=='B':return deficit(reference.sum(-1),current.sum(-1)).mean()
    raise ValueError(tag)

def event(model,pair):
    scores=[]
    for r in pair['rows']:
        logprob=model.logp(model.hidden(r,'p'))
        y=torch.tensor(r['y'],device=logprob.device)
        scores.append(logprob.gather(1,y[:,None]).sum())
    assert len(scores)==2
    return torch.stack(scores)

@torch.no_grad()
def references(model,bank):
    return torch.stack([event(model,x) for x in bank['pairs']]).detach()

@torch.no_grad()
def summary(ref,model,bank):
    current=references(model,bank)
    assert torch.isfinite(current).all() and (current<=1.e-4).all()
    values={}
    for key in ('fit','probe'):
        ids=bank[key]
        a,b=ref[ids],current[ids]
        base,now=a.sum(1).exp(),b.sum(1).exp()
        values[key]=dict(n=len(ids),initial=float(base.mean()),final=float(now.mean()),
              drop=float((base-now).relu().mean()),gain=float((now-base).relu().mean()),
              above=sum(x>1.e-4 for x in (now-base).tolist()),
              below=sum(x<-1.e-4 for x in (now-base).tolist()),
              single=float(loss(a,b,'U')),joint=float(loss(a,b,'B')),
              by_pair=[dict(f=bank['pairs'][i]['f'],q=bank['pairs'][i]['q'],p0=x,p=y)
                       for i,x,y in zip(ids,base.tolist(),now.tolist(),strict=True)])
    return values

def backward(model,tag,batch,bank,ref,alpha=.5):
    # Accumulate the two event gradients separately to keep activation memory bounded.
    metrics=[]
    for i in batch:
        z=event(model,bank['pairs'][i])
        term=loss(ref[i],z,tag)
        if not torch.isfinite(term):raise FloatingPointError('invalid protection term')
        (alpha*term/len(batch)).backward()
        metrics.append(float(term.detach()))
    return sum(metrics)/len(metrics)
