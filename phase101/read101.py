"""Sealed query lists, weak feedback and sample-space ridge. No ground-truth data."""
from plan101 import K, G, D, N, stage
import torch
import torch.nn.functional as F
import math


def ridge_map(x):
    # For n <= d use X^T (X X^T + .01 I)^(-1).
    a = x.double()
    if len(a) <= a.size(1):
        r = a @ a.T
        r.diagonal().add_(.01)
        return torch.cholesky_solve(a, torch.linalg.cholesky(r)).T
    r = a.T @ a
    r.diagonal().add_(.01)
    return torch.cholesky_solve(a.T, torch.linalg.cholesky(r))


def views(device):
    data = {}
    for name in ("short", "long"):
        parts = [torch.load(stage(69)/f"record{i}_{name}.pt",map_location=device,
                            weights_only=True) for i in range(7)]
        data[name] = {key:torch.cat([p[key] for p in parts]) for key in ("x","v","y")}
        assert data[name]["x"].shape == (N,2048) and data[name]["v"].shape == (N,K)
    return data


def sealed_priority(ids, priority, gaps, quota):
    assert set(ids) == set(priority) and len(ids)==len(priority)==len(set(ids))
    order = {j:a for a,j in enumerate(priority)}
    return sorted(sorted(range(len(ids)), key=lambda i:(gaps[i],order[ids[i]]))[:quota])


def vote(long, mask, scores, dates):
    original = scores.masked_fill(~mask,-torch.inf).argmax(1)
    if len(long) <= 8:
        return original,original
    sim = (long @ long.T).masked_fill(dates[:,None]==dates[None,:],-torch.inf)
    near = sim.topk(8, dim=1)
    count = mask[near.indices].sum(1).masked_fill(~mask,-1)
    win = scores.masked_fill(count != count.amax(1,keepdim=True),-torch.inf).argmax(1)
    chosen = torch.where(near.values[:,-1].isfinite(), win, original)
    return original,chosen


def credit(anchors, rest, old, new, history, routes, receipts):
    # Same one-dimensional correction as phase80. Compute all rowwise
    # queue comparisons in one tensor, avoiding a dense (150,150) kernel.
    y = F.one_hot(old,K).double()
    diff = torch.where(old!=new)[0]
    if len(diff)==0 or len(rest)==0:
        return y
    h = rest.double() @ anchors
    idx = routes[history]
    qpred = h.new_zeros((len(rest),G))
    qpred.scatter_add_(1,idx,h @ y)
    qpred.sub_(F.one_hot(receipts,G))
    a,b = idx[:,old[diff]],idx[:,new[diff]]
    c = (h[:,diff]*(qpred.gather(1,b)-qpred.gather(1,a))).sum(0)
    den = (h[:,diff].square()*(a!=b)).sum(0)*2
    alpha = torch.where(den>1.e-25,(-c/den.clamp_min(1.e-25)).clamp(0,1),0.)
    y[diff,old[diff]] = 1.-alpha
    y[diff,new[diff]] = alpha
    return y


def fill(short, mask, used, z, targets):
    w = (z @ targets).float()
    guess = (short @ w).masked_fill(~mask,-torch.inf).argmax(1)
    all_y = F.one_hot(guess,K).float()
    all_y[used] = targets.float()
    return all_y.double()


def gap(z):
    v = z.topk(2,dim=1).values
    return (v[:,0]-v[:,1]).tolist()


class History:
    def __init__(self):
        self.blocks = []
        self.w = None

    def ask(self, packet, ids, priority):
        device = packet["short"]["x"].device
        ix = torch.tensor(ids,device=device)
        x = packet["short"]["x"][ix]
        scores = None if self.w is None else x @ self.w
        gaps = [0.]*len(ids) if scores is None else gap(scores)
        pick = sealed_priority(ids,priority,gaps,len(ids)//5)
        sel = torch.zeros(len(ids),dtype=torch.bool,device=device)
        sel[pick] = True
        raw = packet["short"]["y"][ix] if scores is None else scores.argmax(1)
        # The privileged all-catalog branch is isolated downstream.
        return (x,ix,sel),dict(pick=pick, before=raw.tolist())

    def observe(self, packet, proposal, table, receipts):
        x,ix,sel = proposal
        t = len(self.blocks)
        r = torch.tensor(receipts,device=x.device)
        q = torch.tensor(table,device=x.device)
        ok = q[None]==r[:,None]
        assert len(x)==len(r) and (ok.sum(1)==15).all()
        self.blocks.append((x,ix,sel,r,q,ok,torch.full_like(r,t)))
        xs,ids,take,obs,tables,masks,age = zip(*self.blocks)
        s,i,used,receipts,mask,dates = map(torch.cat,(xs,ids,take,obs,masks,age))
        z = ridge_map(s[used])
        lu = i[used]
        initial,new = vote(packet["long"]["x"][lu], mask[used],packet["long"]["v"][lu],dates[used])
        y = credit(z,s[~used],initial,new,dates[~used],torch.stack(tables),receipts[~used])
        targets = [fill(s,mask,used,z,y),fill(s,mask,used,z,F.one_hot(initial,K).double())]
        # Only the high-budget control observes all training long features.
        _,full = vote(packet["long"]["x"][i],mask,packet["long"]["v"][i],dates)
        targets.append(F.one_hot(full,K).double())
        w = (ridge_map(s) @ torch.cat(targets,1)).float()
        assert torch.isfinite(w).all()
        self.w = w[:,:K].contiguous()
        return torch.stack(w.split(K,dim=1)),dict(n=len(s),purchased=len(lu),
                changed=int((initial!=new).sum()),reweighted=float(1.-y.gather(1,initial[:,None]).mean()))
