"""Single-card analytical adaptation given frozen option scores and delayed pair receipts.

The observation stream never contains a validation answer. Cross-task statistics
are valid under the fixed (outcome independent) training order and query budget.
"""
from design import *
import torch
import torch.nn.functional as F
import numpy as np
import json
import time
import sys

WIDTH=12
def center(p):
    return p-p.mean(1,keepdim=True)

def fields(logits,decision):
    # [question, 4 original option identities, 4 presentation orders]
    p=logits.softmax(1)
    raw=p[:,:,0]
    mean=p.mean(2)
    geom=logits.mean(2).softmax(1)
    vote=F.one_hot(decision.long(),4).double().mean(1)
    paths=torch.stack((raw,mean,geom,vote),-1)
    spread=p.std(2,unbiased=False)
    hi=p.amax(2)
    lo=p.amin(2)
    rest=p[:,:,1:].mean(2)
    peak=(p==p.amax(1,keepdim=True)).double()
    maxconf=p.amax(1,keepdim=True)
    gap=mean.amax(1,keepdim=True)-mean.topk(2,dim=1).values[:,1:]
    # Same scalar head for each option. No global semantic meaning of A/B/C/D.
    x=torch.stack((raw,mean,geom,vote,hi,lo,spread,rest,
        (peak*maxconf).mean(2),peak[:,:,0],mean.square(),geom.square(),
        vote*mean,gap*mean,(raw-rest).abs(),mean*spread),-1)
    return paths,center(x)

def writes(p,m,checked,review):
    # All alternatives are fixed functions of information in this support set.
    def normalize(y):
        y=(y+1.e-10)*m
        return y/y.sum(1,keepdim=True)
    def top(y):
        peak=y.masked_fill(~m,-torch.inf).amax(1,keepdim=True)
        eq=(y==peak)&m
        return eq.double()/eq.sum(1,keepdim=True)
    prior=m.double()/2.
    raw,mean,geom,vote=p.unbind(2)
    a,b,c,d=map(normalize,(raw,mean,geom,vote))
    start=(b+c)*.5
    agree=(a.argmax(1)==b.argmax(1))[:,None]
    sure=(b.amax(1,keepdim=True)>.8)
    v=torch.stack([a-prior,b-prior,c-prior,d-prior,top(raw)-prior,
      top(mean)-prior,top(geom)-prior,top(vote)-prior,(top(mean)-b)*sure,
      (a-b)*agree,(a-b)*(~agree),(d-b)*(~sure)],-1)
    v[checked]=0.
    y=torch.where(checked[:,None],top(review),start)
    assert torch.allclose(y.sum(1),torch.ones_like(y[:,0])) and v.sum(1).abs().max()<1.e-8
    return y,v

def make_unit(o,logits,actual,review,h,eval_x,r,j):
    dev=h.device
    ix=torch.as_tensor(o["ix"],device=dev)
    mask=torch.as_tensor(o["mask"],device=dev,dtype=torch.bool)
    assert ix.unique().numel()==N and mask.shape==(N,4) and (mask.sum(1)==2).all()
    p,x=fields(logits[ix],actual[ix])
    checked=torch.isfinite(review[ix,0])
    assert torch.nonzero(checked).flatten().tolist()==list(ANCHORS)
    a=review[ix].nan_to_num()
    eye=torch.eye(x.size(-1),device=dev,dtype=x.dtype)
    aff=[]
    matrices=[]
    paths=[]
    grams=p.new_zeros((WIDTH,WIDTH))
    rhs=p.new_zeros((WIDTH,2))
    pending=None
    # Compare four procedures by mean square loss. Constants independent of
    # the procedure cancel. Ties favor arithmetic pooling.
    pref=torch.tensor([1,0,2,3],device=dev)
    gtor=torch.Generator(device="cpu").manual_seed(112700+G*r+j)
    for k in BUDGETS[1:]:
        if k in (32,128):
            b=8 if k==32 else 32
            f,mat=pending
            z=x[b:k]@mat
            base=p[b:k,:,f]+z[:,:,0]
            # The matrix and workflow below are those selected before this packet.
            u=(mask[b:k].double()-1./3)/(2./3)
            null=u[torch.randperm(k-b,generator=gtor).to(dev)]
            err=torch.stack([u-base,null-base],2).reshape(-1,2)
            dz=z[:,:,1:].reshape(-1,WIDTH)
            grams+=(dz.T@dz)*(24./(k-b))
            rhs+=(dz.T@err)*(24./(k-b))
        receipt=(mask[:k].double()-1./3)/(2./3)
        loss=(p[:k]-receipt[:,:,None]).square().sum((0,1))
        flow=int(pref[loss[pref].argmin()])
        y,d=writes(p[:k],mask[:k],checked[:k],a[:k])
        xt=x[:k].reshape(4*k,-1)
        target=torch.cat([(y-p[:k,:,flow])[:,:,None],d],-1).reshape(4*k,WIDTH+1)
        mat=torch.linalg.solve(xt.T@xt+eye,xt.T@target)
        assert torch.isfinite(mat).all()
        if k in (8,32):pending=(flow,mat)
        matrices.append(mat)
        paths.append(flow)
        # Same support affinity as the frozen 16-request selector in phase 107.
        q=h[ix[:k]]
        v=q.sum(0)
        bias=(v.square().sum()-q.square().sum())/(k*(k-1))
        aff.append((eval_x@v)*(2./k)-bias)
    return dict(mats=torch.stack(matrices),path=torch.tensor(paths,device=dev),
                gram=grams,rhs=rhs,aff=torch.stack(aff),support=ix,mask=mask)

def state(o):
    return {k:v.cpu().numpy() for k,v in o.items()}

def read_cached(src,device):
    m=G*(R*N+DEV+HOLD)
    z=torch.full((m,4,5),torch.nan,device=device,dtype=torch.float64)
    y=torch.full((m,4),-1,dtype=torch.long,device=device)
    h=torch.full((m,2048),torch.nan,device=device)
    parts=json.loads((src/"complete.json").read_text())["parts"]
    for part in parts:
        k,i=part["k"],part["start"]
        with np.load(src/f"batch{k}_{i:05d}.npz",allow_pickle=False) as b:
            assert json.loads(str(b["meta"]))==part
            ix=torch.as_tensor(b["ix"],device=device)
            assert torch.isnan(z[ix,0,k]).all()
            z[ix,:,k]=torch.as_tensor(b["score"],device=device,dtype=z.dtype)
            if k<4:y[ix,k]=torch.as_tensor(b["decision"],device=device)
            if k==0:h[ix]=torch.as_tensor(b["x"],device=device)
    assert torch.isfinite(h).all() and torch.isfinite(z[:,:,:4]).all()
    assert (y>=0).all() and (y<4).all()
    assert torch.isfinite(z[:,0,4]).sum()==24*R*G
    return z[:,:,:4],y,z[:,:,4],h.double()

def atomic(out_file,**fields):
    tmp=out_file.with_suffix(".pending")
    with tmp.open("wb") as f:np.savez_compressed(f,**fields)
    tmp.replace(out_file)

def all_orders():
    for rep in range(R):
        for order in ORDERS:
            yield tuple(rep*G+j for j in order)

def controls():
    # Same last history, target, and # calls. All preceding training rows are distinct.
    for rep in range(R):
        for j in range(G):
            for k in range(G):
                if k!=j:
                    yield tuple(((rep+d)%R)*G+k for d in (2,1,0))+(rep*G+j,)

def coefficients(g,b,paths):
    gpu=g.device
    ix=torch.as_tensor(list(paths),device=gpu)
    eye=torch.eye(WIDTH,dtype=g.dtype,device=gpu)
    a=g[ix].cumsum(1)
    c=b[ix].cumsum(1)
    a=torch.cat((torch.zeros_like(a[:,:1]),a[:,:-1]),1)
    c=torch.cat((torch.zeros_like(c[:,:1]),c[:,:-1]),1)
    sol=torch.linalg.solve(eye+a,c)
    assert torch.isfinite(sol).all() and (sol[:,0]==0).all()
    return sol

@torch.no_grad()
def main():
    begin=time.monotonic()
    assert torch.cuda.device_count()==1 and not (HERE/"complete.json").exists()
    assert not (HERE/"labels.json").exists()
    src=HERE.parent/"trial112"
    obs=json.loads((HERE/"schedule.json").read_text())
    assert set(obs)=={"streams","tests"}
    z,y,a,h=read_cached(src,"cuda")
    targets=sum([t["ids"] for t in obs["tests"]],[])
    assert len(targets)==len(set(targets))==G*(DEV+HOLD)
    x=h[targets]
    pack=[]
    for r,episodes in enumerate(obs["streams"]):
        assert len(episodes)==G
        for j,o in enumerate(episodes):
            assert set(o)=={"ix","mask"}
            pack.append(make_unit(o,z,y,a,h,x,r,j))
        print("unit",r,time.monotonic()-begin,flush=True)
    assert len(pack)==R*G
    bank={k:torch.stack([v[k] for v in pack]) for k in pack[0]}
    assert set(range(len(z)))-set(bank["support"].flatten().tolist())==set(targets)
    for tag,paths in [("regular",all_orders()),("same",controls())]:
        bank[tag]=coefficients(bank["gram"],bank["rhs"],paths)
    e=torch.as_tensor(targets,device=z.device)
    workflows,features=fields(z[e],y[e])
    bank.update(ids=e,procedures=workflows,features=features,actual=y[e,0])
    atomic(HERE/"study.npz",**state(bank))
    # To audit training without distributing model hidden states, retain only
    # aligned four-option scores, choices and a support-only receipt trace.
    atomic(HERE/"numeric.npz",scores=z.float().cpu().numpy(),decisions=y.byte().cpu().numpy(),
             extra=a.float().cpu().numpy())
    note=dict(seconds=time.monotonic()-begin,peak=torch.cuda.max_memory_allocated(),
            units=len(pack),ordinary=bank["regular"].shape[0],matched=bank["same"].shape[0])
    (HERE/"complete.json").write_text(json.dumps(note)+"\n")
    print("complete",note,flush=True)

if __name__=="__main__":main()
