"""Re-use the frozen features, controls and intervention. Run blind, then supervised."""
from itertools import combinations
import json
import os
import subprocess
import time
import numpy as np
import torch

from prior import ROOT,SOURCE,Prefix,read_new,pack,tensor
from archive import Study,evidence,validate_pair
from signals import load
from schedule import orders
from settings import FRESH,DRAWS,priority
from rules import EPS

DATA=ROOT.parent/"trial140"
BLIND=ROOT.parent/"trial141"
SUP=ROOT.parent/"trial142"
SEEN=ROOT.parent/"trial138"


def neutral():
    with np.load(DATA/"index.npz",allow_pickle=False) as f:
        rows=f["rows"]
    blocks=[]
    for m in json.loads((DATA/"complete.json").read_text())["parts"]:
        assert m["k"]==0
        with np.load(DATA/f"part0_{m['i']:05d}.npz",allow_pickle=False) as f:
            assert json.loads(str(f["meta"]))==m
            blocks.append(f["x"])
    x=np.concatenate(blocks)
    assert x.shape==(len(rows),2048) and (rows[:,0]==-1).all()
    assert np.allclose((x*x).sum(1),1.,atol=.0001)
    for t,n in enumerate(FRESH):
        assert set(rows[rows[:,1]==t,2])==set(range(n))
    return rows[:,:5],tensor(x)


def labels(tasks,c):
    # File contains only the d=16..23 training probes. Never used by fit or candidate generation.
    with np.load(ROOT/"probe.npz",allow_pickle=False) as f:
        r,y=f["rows"],f["events"]
    assert set(r[:,2])==set(range(16,24)) and y.dtype==bool
    assert len(r)==len(y) and set(r[:,0])=={0,1} and set(r[:,1])==set(range(8))
    out=[]
    for t,(_,_,b,_) in enumerate(tasks):
        ix=(r[:,0]==c)&(r[:,1]==t)
        assert np.array_equal(r[ix],b.rr[:,:6])
        events=y[ix]
        assert np.all(np.bincount(b.back,weights=events)==1)
        out.append(np.maximum.accumulate(events[b.index],axis=1)[b.back,b.turn])
    return out


def pool(engine,seq,order,s,p):
    src=order[s]
    cand=engine.prev.candidates[src]
    hard,gap=cand.hardest(p.w)
    log=np.full((8,7),-1,dtype=int)
    for i in np.flatnonzero(hard>=0):
        k=hard[i]
        assert gap[k]!=0.
        clash=gap[k]<0.
        if clash:
            _,pair,_=cand.examples(np.arange(8)==i,hard,gap)
            yes1,yes2=engine.votes[src][k].astype(int)
            gain=validate_pair(p,pair,[seq[h][2] for h in range(s+1,s+4)])
            trial=int((gain>EPS).sum()>=2 and gain.mean()>EPS)
            keep=yes1+yes2+trial>=2
        else:
            yes1=yes2=trial=-1
            keep=True
        log[i]=[k,cand.y[k],clash,yes1,yes2,trial,keep]
    return log


def get_pairs(cand,log):
    pairs={}
    for i in np.flatnonzero(log[:,6]==1):
        k,y=log[i,:2]
        assert k in cand.ids[i] and cand.y[k]==y
        # Identical to Candidates.examples. Only the counts use gap.
        _,pair,stats=cand.examples(np.arange(8)==i,log[:,0],np.zeros(len(cand.y)))
        assert stats[:2]==[1,1]
        pairs[int(i)]=pair
    return pairs


def exact(probe,y,w):
    # One output column per alternative. All turns of all fields must match.
    raw=(probe.x@w>=.5).cpu().numpy()
    state=np.maximum.accumulate(raw[probe.index],axis=1)[probe.back,probe.turn]
    ok=state==y[:,None]
    out=np.ones((8,w.shape[1]),bool)
    np.logical_and.at(out,probe.rr[:,2]-16,ok)
    return out.sum(0)


def select(p,hist,pairs,ranks,probes,audit):
    # Formal current state, including all prior additions, and a no-op.
    combos=[()]+[sub for k in (1,2) for sub in combinations(ranks[-1][np.isin(ranks[-1],list(pairs))].tolist(),k)]
    W=torch.stack([p.augment(hist+[pairs[i] for i in sub]) for sub in combos],dim=1)
    scores=np.stack([exact(b,y,W) for b,y in probes],axis=1)
    changes=scores-scores[:1]
    def quality(i):
        d=changes[i]
        return (int(d.sum()),int((d>0).sum()),-int((d<0).sum()),-len(combos[i]))
    best=max(range(len(combos)),key=quality)
    if changes[best].sum()<=0:
        best=0
    take=combos[best]
    if audit is not None:
        for k in {best,len(combos)-1}:
            p.augment(hist+[pairs[i] for i in combos[k]],audit)
    # Save every candidate score for a separate local reconstruction of the choice.
    table=np.full((256,3),-1,dtype=np.int16)
    for sub,v in zip(combos,scores):
        table[sum(1<<i for i in sub)]=v
    choices=[take]
    for perm in ranks[:DRAWS]:
        choices.append(tuple(i for i in perm if i in pairs)[:len(take)])
    assert all(len(q)==len(take) for q in choices)
    return choices,table,W[:,0],W[:,best]


def flow(engine,order,j,ref,target,new,checks):
    c=engine.c
    trained=target is not None
    seq=[engine.tasks[t] for t in order]
    n=1+DRAWS if trained else 2
    history=[[] for _ in range(n)]
    out={}
    if trained:
        out["table"]=np.full((4,256,3),-1,dtype=np.int16)
        out["near"]=np.zeros((4,2,len(engine.prev.oldpos)),bool)
        out["chosen"]=np.zeros((4,n,8),bool)
    else:
        out["log"]=np.full((4,8,7),-1,dtype=np.int32)
        out["priority"]=np.stack([priority(c,j,s) for s in range(4)])
        out["mask"]=engine.prev.masks[j,0]
    out["counts"]=np.zeros((4,n),int)
    hx,hy,post=[],[],[]
    out["order"]=np.asarray(order)
    out["bound"]=np.cumsum([0]+[len(z[3].rr) for z in seq])
    old_x=torch.cat([z[3].x for z in seq])
    for t,(fit,_,_,test) in enumerate(seq):
        wt,y=tensor(fit.training(fit.targets(np.zeros((1,16)),"N"))[0])
        hx.append(fit.x*wt[:,None])
        hy.append(y)
        p=Prefix(torch.cat(hx),torch.cat(hy))
        audit=checks if j%16==0 and t>=4 else None
        if t>=4:
            s=t-4
            src=order[s]
            cand=engine.prev.candidates[src]
            if trained:
                log=ref["log"][j,s]
                ranks=ref["priority"][j,s]
            else:
                log=out["log"][s]=pool(engine,seq,order,s,p)
                mask=out["mask"][s]
                assert np.array_equal(log[mask],ref["log"][j,s,mask])
            pairs=get_pairs(cand,log)
            if trained:
                probes=[(seq[h][2],target[order[h]]) for h in range(s+1,t)]
                assert len(probes)==3 and src not in order[s+1:t] and order[t] not in order[s+1:t]
                choices,table,before,after=select(p,history[0],pairs,ranks,probes,audit)
                out["table"][s]=table
                # Held-out labels are unavailable here. Store predictions for the matching
                # three operations only. All unrelated slots remain false.
                lo,hi=out["bound"][[s+1,t]]
                out["near"][s,:,lo:hi]=(torch.stack([before,after])@old_x[lo:hi].T>=.5).cpu().numpy()
                for a,q in enumerate(choices):
                    for i in q:
                        out["chosen"][s,a,i]=True
            else:
                choices=[(),tuple(i for i in pairs if mask[i])]
            for a,sub in enumerate(choices):
                history[a].extend(pairs[i] for i in sub)
                out["counts"][s,a]=len(sub)
        w=torch.stack([p.augment(h,audit) for h in history],dim=1)
        if trained and t>=4:
            assert torch.allclose(w[:,0],after,atol=1.e-9,rtol=0)
        post.append((w.T@test.x.T>=.5).cpu().numpy())
    post=np.concatenate(post,axis=1)
    final=(w.T@old_x.T>=.5).cpu().numpy()
    assert np.array_equal(post[:,out["bound"][-2]:],final[:,out["bound"][-2]:])
    if trained:
        out["near"]=pack(out["near"])
    out.update(w=w.T.cpu().numpy(),post=pack(post),final=pack(final))
    for k,x in (("fresh",new),("prior",engine.x),("same",engine.prev.fresh)):
        out[k]=pack((w.T@x.T>=.5).cpu().numpy())
    return out

@torch.no_grad()
def main():
    clock=time.monotonic()
    trained=ROOT==SUP
    assert ROOT in (BLIND,SUP) and torch.cuda.device_count()==1
    assert (ROOT/"probe.npz").exists()==trained
    assert not any((ROOT/k).exists() for k in ("complete.json","inputs.json","events.npz","local_ids.json","labels.json"))
    for prev in (DATA,SEEN,BLIND if trained else SOURCE):
        assert (prev/"exit1").read_text().strip()=="0"
    if not trained:
        assert not (SUP/"probe.npz").exists()
    meta=dict(device=torch.cuda.get_device_name(),checks=[],has_probe=trained,
              arms=(["gt"]+["draw"+str(i) for i in range(DRAWS)]) if trained else ["base","rp"])
    groups=load(SOURCE,False)
    previous,extra=read_new(),evidence()
    positions,new=neutral()
    for c,tasks in enumerate(groups):
        engine=Study(c,tasks,previous,extra,"N")
        np.savez(ROOT/f"pos{c}.npz",fresh=positions,prior=engine.pos,same=engine.prev.pos,old=engine.prev.oldpos)
        if trained:
            file=BLIND/f"out{c}.npz"
            keys=("order","log","priority")
            target=labels(tasks,c)
        else:
            file=SEEN/f"outN{c}.npz"
            keys=("order","log","mask","counts","prior","same","post","final","w")
            target=None
        with np.load(file,allow_pickle=False) as z:
            ref={k:z["fresh" if k=="prior" else k] for k in keys}
        assert np.array_equal(ref["order"],list(orders()))
        records=[]
        checks=[]
        for j,order in enumerate(orders()):
            records.append(flow(engine,order,j,ref,target,new,checks))
            if j%16==0:
                print("block",c,j,round(time.monotonic()-clock,2),flush=True)
        assert checks and max(checks)<1.e-8
        meta["checks"].append(max(checks))
        out={k:np.stack([r[k] for r in records]) for k in records[0]}
        assert all(np.isfinite(v).all() for v in out.values())
        if not trained:
            for k in ("post","final","prior","same"):
                assert np.array_equal(out[k],ref[k][:,[0,2]]),k
            assert np.array_equal(out["counts"],ref["counts"][...,[0,2]])
            assert np.array_equal(out["mask"],ref["mask"])
            assert np.allclose(out["w"],ref["w"][:,[0,2]],atol=1.e-8,rtol=0.)
        else:
            assert (out["counts"]==out["counts"][:,:,:1]).all()
        np.savez_compressed(ROOT/f"out{c}.npz",**out)
    subprocess.run(["python","-B","isolate.py"],cwd=ROOT,check=True,
                   env={**os.environ,"CUDA_VISIBLE_DEVICES":""})
    meta.update(clean=json.loads((ROOT/"clean.json").read_text()),seconds=time.monotonic()-clock,
                peak=torch.cuda.max_memory_allocated(),sealed=time.time())
    (ROOT/"complete.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
