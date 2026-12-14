"""Keep the previous candidate, label and pair fixed. Vary only admission."""
import json
import os
import subprocess
import time
import numpy as np
import torch
from prior import ROOT,SOURCE,Test,Prefix,read_new,pack,tensor
from schedule import orders
from signals import load
from rules import EPS,NAMES,NEW

INPUT=ROOT.parent/"trial137"


def evidence():
    with np.load(INPUT/"index.npz",allow_pickle=False) as z:
        rows=z["rows"]
    meta=json.loads((INPUT/"complete.json").read_text())
    blocks=[[],[],[]]
    for p in meta["parts"]:
        k=p["k"]
        with np.load(INPUT/f"part{k}_{p['i']:05d}.npz",allow_pickle=False) as z:
            assert json.loads(str(z["meta"]))==p
            blocks[k].append(z["margin"] if k else z["x"])
    x,pre,late=[np.concatenate(v) for v in blocks]
    slots=rows[rows[:,0]>=0]
    fresh=rows[rows[:,0]<0]
    assert np.isfinite(x).all() and np.isfinite(pre).all() and np.isfinite(late).all()
    assert len(pre)==len(late)==len(slots) and x.shape==(len(fresh),2048)
    assert np.allclose((x*x).sum(1),1.,atol=.0001)
    for t,n in enumerate(NEW):
        assert set(fresh[fresh[:,1]==t,2])==set(range(n))
    return fresh[:,:5],tensor(x),slots,np.column_stack((pre>=0.,late<0.))


def text_support(a,views,y):
    # In both columns True means already supplied by this user turn.
    seen=np.zeros((len(a.index),2),bool)
    out=np.zeros_like(views)
    for i,(back,v) in enumerate(zip(a.back,views)):
        out[i]=(~seen[back])&(v==bool(y[i]))
        seen[back]|=v
    return out


def validate_pair(p,pair,probes):
    trial=p.augment([pair])
    w=torch.stack([p.w,trial],dim=1)
    # No current-task probe. The completed intervening tasks are s+1, s+2 and s+3.
    assert len(probes)==3
    return np.array([float(probe.score((probe.x@w).cpu().numpy())[0]) for probe in probes])


class Study:
    def __init__(self,c,tasks,prev,extra,mode):
        self.c=c
        self.oracle=mode=="O"
        self.mode="N" if self.oracle else mode
        self.prev=Test(c,tasks,prev,self.mode)
        self.tasks=tasks
        self.pos,self.x,slots,views=extra
        self.votes=[]
        for t,(_,arch,probe,_) in enumerate(tasks):
            probe.prepare_probe(self.mode!="N")
            use=(slots[:,0]==c)&(slots[:,1]==t)
            assert np.array_equal(slots[use,:6],arch.rr[:,:6])
            self.votes.append(text_support(arch,views[use],self.prev.candidates[t].y))

    def stream(self,order,j,checks):
        seq=[self.tasks[t] for t in order]
        bounds=np.cumsum([0]+[len(v[3].rr) for v in seq])
        masks=self.prev.masks[j,0]
        hx,hy,post=[],[],[]
        history=[[] for _ in NAMES]
        # Indices, assumed event, disagreement, both text votes, trial vote, and gate.
        log=np.full((4,8,7),-1,dtype=int)
        benefit=np.zeros((4,8,3))
        counts=np.zeros((4,len(NAMES)),dtype=int)
        norm=np.zeros((4,len(NAMES)))
        for t,(fit,_,_,test) in enumerate(seq):
            wt,y=tensor(fit.training(fit.targets(np.zeros((1,16)),self.mode))[0])
            hx.append(fit.x*wt[:,None])
            hy.append(y)
            p=Prefix(torch.cat(hx),torch.cat(hy))
            if t>=4:
                s=t-4
                source=order[s]
                cand=self.prev.candidates[source]
                hard,gap=cand.hardest(p.w)
                for i in np.flatnonzero(masks[s]&(hard>=0)):
                    idx=hard[i]
                    _,pair,stats=cand.examples(np.arange(8)==i,hard,gap)
                    assert stats[:2]==[1,1] and gap[idx]!=0.
                    conflict=gap[idx]<0.
                    gate=True
                    if conflict:
                        yes1,yes2=map(bool,self.votes[source][idx])
                        delta=validate_pair(p,pair,[seq[k][2] for k in range(s+1,t)])
                        benefit[s,i]=delta
                        trial=bool((delta>EPS).sum()>=2 and delta.mean()>EPS)
                        gate=(int(yes1)+int(yes2)+int(trial))>=2
                        if self.oracle:
                            a=seq[s][1]
                            first=int(a.truth[a.back[idx]].argmax())
                            u=a.turn[idx]
                            gate=bool(u<=first and int(u==first)==cand.y[idx])
                    else:
                        yes1=yes2=trial=-1
                    log[s,i]=[idx,cand.y[idx],conflict,yes1,yes2,trial,gate]
                    admit=(False,True,gate,not conflict,not conflict or (yes1 and yes2),
                           not conflict or trial,conflict and gate,not conflict or not gate)
                    for k,accept in enumerate(admit):
                        if accept:
                            history[k].append(pair)
                            counts[s,k]+=1
            audit=checks if j%16==0 and t==7 else None
            w=torch.stack([p.augment(h,audit) for h in history],dim=1)
            if t>=4:
                norm[t-4]=(w-w[:,:1]).norm(dim=0).cpu().numpy()
            post.append((w.T@test.x.T>=.5).cpu().numpy())
        post=np.concatenate(post,axis=1)
        final=(w.T@torch.cat([v[3].x for v in seq]).T>=.5).cpu().numpy()
        assert (post[:,:bounds[4]]==post[0,:bounds[4]]).all()
        assert np.array_equal(post[:,bounds[-2]:],final[:,bounds[-2]:])
        fresh=(w.T@self.x.T>=.5).cpu().numpy()
        same=(w.T@self.prev.fresh.T>=.5).cpu().numpy()
        return dict(order=np.array(order),bound=bounds,post=pack(post),final=pack(final),
                    fresh=pack(fresh),same=pack(same),mask=masks,log=log,benefit=benefit,
                    counts=counts,norm=norm,w=w[:,:3].T.cpu().numpy())

@torch.no_grad()
def main():
    start=time.monotonic()
    gt=ROOT.name=="trial139"
    assert ROOT.name in ("trial138","trial139") and torch.cuda.device_count()==1
    assert (ROOT/"events.npz").exists()==gt
    assert not any((ROOT/n).exists() for n in ("complete.json","inputs.json","local_ids.json","labels.json"))
    assert (INPUT/"exit1").read_text().strip()=="0"
    if gt:
        assert (ROOT.parent/"trial138"/"exit1").read_text().strip()=="0"
    else:
        assert not (ROOT.parent/"trial139"/"events.npz").exists()
    groups=load(SOURCE,gt)
    prior,extra=read_new(),evidence()
    modes=["O","S","G"] if gt else ["N"]
    meta=dict(modes=modes,device=torch.cuda.get_device_name(),arms=NAMES,checks=[],files=[])
    for c,tasks in enumerate(groups):
        for m in modes:
            engine=Study(c,tasks,prior,extra,m)
            if m==modes[0]:
                np.savez(ROOT/f"pos{c}.npz",pos=engine.pos,same=engine.prev.pos,old=engine.prev.oldpos)
            out=[]
            checks=[]
            for j,order in enumerate(orders()):
                out.append(engine.stream(order,j,checks))
                if j%16==0:
                    print("block",c,modes.index(m),j,round(time.monotonic()-start,2),flush=True)
            assert checks and max(checks)<1.e-8
            meta["checks"].append(max(checks))
            result={k:np.stack([r[k] for r in out]) for k in out[0]}
            assert all(np.isfinite(v).all() for v in result.values())
            ref="N" if m=="O" else m
            old=ROOT.parent/("trial135" if ref=="N" else "trial136")
            with np.load(old/f"out{ref}{c}.npz",allow_pickle=False) as z:
                for k,v in (("post","post"),("final","final"),("same","fresh")):
                    assert np.array_equal(result[k][:,:2],z[v][:,:2]),(k,v)
                assert np.array_equal(z["masks"][:,0],result["mask"])
                assert np.array_equal(z["stats"][:,:,0,1],result["counts"][:,:,1])
                assert np.array_equal(z["stats"][:,:,0,2],(result["log"][...,2]==1).sum(-1))
            name=f"out{m}{c}.npz"
            np.savez_compressed(ROOT/name,**result)
            meta["files"].append(name)
    subprocess.run(["python","-B","isolate.py"],cwd=ROOT,check=True,
                   env={**os.environ,"CUDA_VISIBLE_DEVICES":""})
    meta.update(clean=json.loads((ROOT/"clean.json").read_text()),seconds=time.monotonic()-start,
                peak=torch.cuda.max_memory_allocated(),sealed=time.time())
    (ROOT/"complete.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
