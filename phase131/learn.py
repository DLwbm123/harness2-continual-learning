"""Counterfactual teaching before admission. All final predictions use only neutral features."""
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
from signals import load,correction
from schedule import orders
from policy import ARMS,JOINT,decisions,summaries

HERE=Path(__file__).resolve().parent
FORWARD=HERE.parent/"trial131"
ZERO=np.zeros((1,16))


def tensor(a):
    return torch.as_tensor(a,dtype=torch.float64,device="cuda")


def pack(x):
    return np.packbits(x,axis=-1,bitorder="little")


def solve(x,coef,check):
    """Batch of weighted dual ridge fits sharing a matrix of input features."""
    w,y=tensor(coef).unbind(1)
    assert len(x)==w.shape[1] and y.shape==w.shape
    gram=x@x.T
    a=(w[:,:,None]*gram)*w[:,None,:]
    a.diagonal(dim1=-2,dim2=-1).add_(.01)
    beta=torch.cholesky_solve(y.unsqueeze(-1),torch.linalg.cholesky(a)).squeeze(-1)
    result=x.T@(w*beta).T
    if check is not None:
        # Check an ordinary, a raw teacher, a clean teacher and a row intervention.
        for j in ([0,1,9,17] if len(coef)==25 else [0,JOINT]):
            z=x*w[j,:,None]
            h=z@z.T
            h.diagonal().add_(.01)
            ref=z.T@torch.linalg.solve(h,y[j])
            check.append(float((ref-result[:,j]).abs().max().item()))
    return result


class Engine:
    def __init__(self,tasks,mode):
        self.tasks=tasks
        self.mode=mode
        self.archive=np.stack([a.evidence(mode!="N") for _,a,_,_ in tasks])
        self.coverage=[]
        self.ordinary=[]
        self.shadow={}
        self.row=[]
        self.err=[]
        for fit,arch,probe,test in tasks:
            probe.prepare_probe(mode!="N")
            self.coverage.append([probe.covered,len(probe.rr)])
            base=fit.training(fit.targets(ZERO,mode))
            self.ordinary.append(np.repeat(base,25,axis=0))
            # Only used in the row-scoring ablation, never in the formal readout.
            data=arch.training(arch.targets(ZERO,mode))
            one=np.zeros((25,2,data.shape[2]))
            one[17:25]=data*(arch.rr[:,2][None,None,:]==np.arange(8,16)[:,None,None])
            self.row.append(one)
        for s in range(8):
            delta=correction(self.archive[s]).reshape(16,16)
            for j in range(8):
                if j==s:
                    continue
                fit=tasks[j][0]
                combo=self.ordinary[j].copy()
                combo[1:17]=fit.training(fit.targets(delta,mode))
                self.shadow[s,j]=combo

    def screen(self,order,check):
        old=np.zeros((4,3,4,8))
        change=np.zeros((4,3,2,3,8))
        for s in range(4):
            src=order[s]
            xrows=[self.tasks[src][1].x]+[self.tasks[j][0].x for j in order[:s+1]]
            training=[self.row[src]]+[self.ordinary[j] for j in order[:s+1]]
            for step in range(4):
                if step:
                    j=order[s+step]
                    xrows.append(self.tasks[j][0].x)
                    training.append(self.shadow[src,j])
                w=solve(torch.cat(xrows),np.concatenate(training,axis=2),
                        self.err if check and s==1 and step==2 else None)
                def probe_value(i):
                    probe=self.tasks[order[i]][2]
                    return probe.score((probe.x@w).cpu().numpy()).reshape(3,8)
                if step<3:
                    change[s,:,0,step]=probe_value(s+step+1)
                if step:
                    change[s,:,1,step-1]=probe_value(s+step)
                if step==3:
                    for i in range(s+1):
                        old[s,:,i]=probe_value(i)
        assert np.isfinite(old).all() and np.isfinite(change).all()
        # Before the first downstream task, the teaching shadows have made no update.
        assert np.max(np.abs(change[:,:2,0,0]))<1.e-10
        return old,change

    def run(self,order,c,j):
        old,change=self.screen(order,j==0)
        masks,scores=decisions(old,change,c,j)
        seq=[self.tasks[t] for t in order]
        archive=self.archive[order]
        bound=np.cumsum([0]+[len(z[3].rr) for z in seq])
        post=[]
        rows=[]
        coeff=[]
        effects=[]
        table=[]
        for t,(fit,_,_,test) in enumerate(seq):
            shifts=correction(summaries(archive,masks,t))
            table.append(shifts)
            mass=fit.targets(shifts,self.mode)
            tv=.5*np.abs(mass-mass[0]).sum(2)
            changed=(mass.argmax(2)!=mass[0].argmax(1))
            effects.append(np.column_stack([np.full(len(ARMS),tv.shape[1]),(tv>1.e-10).sum(1),
                                             tv.sum(1),changed.sum(1)]))
            # Last column teaches only the fifth task with the joint mask.
            reg=fit.training(mass)
            coeff.append(np.concatenate((reg,reg[[JOINT if t==4 else 0]])))
            rows.append(fit.x)
            w=solve(torch.cat(rows),np.concatenate(coeff,axis=2),self.err if j==0 and t==7 else None)
            post.append((w.T@test.x.T>=.5).cpu().numpy())
            if t==4:
                unseen=(w[:,[0,-1]].T@seq[5][3].x.T>=.5).cpu().numpy()
        post=np.concatenate(post,axis=1)
        final=(w.T@torch.cat([z[3].x for z in seq]).T>=.5).cpu().numpy()
        assert (post[:,:bound[1]]==post[0,:bound[1]]).all()
        assert (post[2:,:bound[4]]==post[0,:bound[4]]).all()
        assert np.array_equal(post[JOINT,bound[4]:bound[5]],post[-1,bound[4]:bound[5]])
        assert np.array_equal(post[:,bound[-2]:],final[:,bound[-2]:])
        assert not np.asarray(table)[:4,2:].any()
        if not masks[JOINT].any():
            assert np.array_equal(final[JOINT],final[0])
        if self.mode!="N":
            assert np.array_equal(final[2],final[4]) and np.array_equal(final[3],final[5])
        unseen=np.pad(unseen,((0,0),(0,max(np.diff(bound))-unseen.shape[1])))
        return dict(order=np.asarray(order),bound=bound,post=pack(post),final=pack(final),unseen=pack(unseen),
                    old=old,change=change,masks=masks,scores=scores,effects=np.asarray(effects),
                    shifts=np.asarray(table),w=w[:,[0,JOINT]].T.cpu().numpy())


@torch.no_grad()
def main():
    t0=time.monotonic()
    assert torch.cuda.device_count()==1 and not (HERE/"complete.json").exists()
    assert HERE.name in ("trial132","trial133")
    gt=HERE.name=="trial133"
    assert (FORWARD/"exit1").read_text().strip()=="0"
    assert gt==(HERE/"events.npz").exists()
    assert not any((HERE/p).exists() for p in ("local_ids.json","train_ids.json","inputs.json","labels.json"))
    if gt:
        assert (HERE.parent/"trial132"/"exit1").read_text().strip()=="0"
    else:
        assert not (HERE.parent/"trial133"/"events.npz").exists()
    modes=["G","S"] if gt else ["N"]
    meta=dict(modes=modes,arms=ARMS,device=torch.cuda.get_device_name(),checks=[],coverage=[],files=[])
    groups=load(FORWARD,gt)
    for c,tasks in enumerate(groups):
        pos=np.concatenate([t[3].rr[:,:5] for t in tasks])
        np.savez(HERE/f"pos{c}.npz",pos=pos)
        for m in modes:
            engine=Engine(tasks,m)
            meta["coverage"].append(engine.coverage)
            out=[]
            for j,order in enumerate(orders()):
                out.append(engine.run(order,c,j))
                if j%8==0:
                    print("block",c,modes.index(m),j,round(time.monotonic()-t0,2),flush=True)
            assert max(engine.err)<1.e-8
            meta["checks"].append(max(engine.err))
            result={k:np.stack([r[k] for r in out]) for k in out[0]}
            assert all(np.isfinite(v).all() for v in result.values())
            assert result["w"].shape==(64,2,2048)
            name=f"out{m}{c}.npz"
            np.savez_compressed(HERE/name,**result)
            meta["files"].append(name)
    subprocess.run(["python","-B","isolate.py"],cwd=HERE,check=True,
                   env={**os.environ,"CUDA_VISIBLE_DEVICES":""})
    meta.update(clean=json.loads((HERE/"clean.json").read_text()),peak=torch.cuda.max_memory_allocated(),
                seconds=time.monotonic()-t0,sealed=time.time())
    (HERE/"complete.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
