"""Only genuine word choices receive the constrained action update."""
import torch
import torch.nn.functional as F

def permitted(model,record):
    h=model.hidden(record,'p')
    out=[]
    for pos,tokens in record['branch']:
        assert tokens[0]==record['y'][pos]and len(tokens)>1
        allowed=torch.tensor(tokens,device=h.device)
        logits=model.net.lm_head(h[pos:pos+1]).float()[0].index_select(0,allowed)
        out.append(F.log_softmax(logits/.85,dim=0))
    return out

@torch.no_grad()
def reference(model,notes):
    reference=[];logp=[]
    for t in notes:
        row=permitted(model,t)
        reference.append([v.detach()for v in row])
        logp.append(sum(float(v[0])for v in row))
    return reference,logp

def path_loss(current,ref,w):
    # Each path node has probability pass_mass under the starting model.
    # First-divergence outcomes induce the same gradient as this chain rule.
    assert 0.<=w<=1.
    nll=0.;pass_mass=1.
    for lp,r in zip(current,ref,strict=True):
        p=r.detach().exp()
        nll=nll-((1.-w)*pass_mass*(p*lp).sum()+w*lp[0])
        pass_mass=pass_mass*p[0]
    return nll

def loss(model,tag,row,ref,w):
    n=len(row['y'])-1
    if tag in ('A','F'):
        ex=dict(p=row['p'],y=row['y'][:-1])
        h=model.hidden(ex,'p')
        ids=torch.tensor(ex['y'],device=h.device)
        return -model.logp(h).gather(1,ids[:,None]).mean(),n
    assert tag in ('H','U','P')
    return path_loss(permitted(model,row),ref,w)/n,len(row['branch'])
