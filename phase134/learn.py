"""Two interventions using the very same delayed, selected and verified positions."""
from pathlib import Path
import json
import os
import subprocess
import time
import numpy as np
import torch
from arms import ARMS,MASKS,REG,STEP_CAP,FRESH
from signals import load,correction
from schedule import orders

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/"trial131"
CACHE=ROOT.parent/"trial134"


def tensor(x):
    return torch.as_tensor(x,device="cuda",dtype=torch.float64)


def pack(x):
    return np.packbits(x,axis=-1,bitorder="little")


def read_new():
    with np.load(CACHE/"index.npz",allow_pickle=False) as f:
        rows=f["rows"]
    parts=[]
    for meta in json.loads((CACHE/"complete.json").read_text())["parts"]:
        assert meta["k"]==0
        with np.load(CACHE/f"part0_{meta['i']:05d}.npz",allow_pickle=False) as z:
            assert json.loads(str(z["meta"]))==meta
            parts.append(z["x"])
    x=np.concatenate(parts)
    assert np.isfinite(x).all() and x.shape==(len(rows),2048)
    assert np.allclose((x*x).sum(1),1.,atol=.0001)
    return rows,x


def frozen_masks(c,mode):
    source=ROOT.parent/("trial132" if mode=="N" else "trial133")
    assert (source/"exit1").read_text().strip()=="0"
    with np.load(source/f"out{mode}{c}.npz",allow_pickle=False) as z:
        assert np.array_equal(z["order"],list(orders()))
        masks=z["masks"][:,list(MASKS)]
    assert masks.shape==(64,3,4,8) and masks.dtype==bool
    assert (masks.sum(-1)<=2).all() and (masks.sum(-1)==masks[:,:1].sum(-1)).all()
    return masks


def plain(x,y):
    a=x@x.T
    a.diagonal().add_(REG)
    l=torch.linalg.cholesky(a)
    w=x.T@torch.cholesky_solve(y[:,None],l)[:,0]
    return w,l


class Prefix:
    def __init__(self,x,y):
        self.x,self.y=x,y
        self.w,self.l=plain(x,y)

    def project(self,v):
        return v-self.x.T@torch.cholesky_solve(self.x@v,self.l)

    def augment(self,examples,check=None):
        if not examples:
            return self.w
        # Woodbury form of exactly appending the weighted additional rows.
        z=torch.cat([v[0] for v in examples])
        target=torch.cat([v[1] for v in examples])
        v=self.project(z.T)
        h=z@v
        h.diagonal().add_(REG)
        out=self.w+v@torch.linalg.solve(h,target-z@self.w)
        if check is not None:
            ref,_=plain(torch.cat([self.x,z]),torch.cat([self.y,target]))
            check.append(float((ref-out).abs().max()))
        return out

    def guide(self,offset,points,cap,projected):
        # The offset is carried in parameters. There are no extra training rows.
        if points is None:
            return offset,0.
        z,y=points
        sign=2*y-1
        residual=sign*(.5-sign*(z@(self.w+offset)-.5)).clamp(0,.5)
        d=z.T@residual
        if projected:
            d=self.project(d[:,None])[:,0]
        effect=z@d
        alpha=(residual@effect).clamp_min(0)/((effect@effect)+REG*(d@d)).clamp_min(1.e-24)
        update=d*torch.minimum(alpha,cap/d.norm().clamp_min(1.e-12))
        return offset+update,float(update.norm())


class Candidates:
    def __init__(self,arch,edits,mode):
        self.x=arch.x
        self.edits=edits
        if mode=="N":
            end=arch.observed.sum(1)-1
            last=np.zeros_like(end)
            np.maximum.at(last,arch.back,np.where(arch.question>=.8,arch.turn,0))
            positive=(arch.turn==end[arch.back])&(arch.turn==last[arch.back])
            known=(arch.turn<last[arch.back])|positive
        else:
            first=arch.truth.argmax(1)[arch.back]
            positive=arch.turn==first
            known=arch.turn<=first
        self.y=positive.astype(int)
        self.sign=tensor(self.y*2-1)
        self.ids=[np.flatnonzero((arch.rr[:,2]==8+i)&known) for i in range(8)]
        assert len(self.edits)==len(self.x)==len(self.y)

    def hardest(self,w):
        gap=(self.sign*(self.x@w-.5)).cpu().numpy()
        out=[]
        for ids in self.ids:
            if len(ids)==0:
                out.append(-1)
                continue
            j=int(ids[gap[ids].argmin()])
            out.append(j if gap[j]<.5 else -1)
        return np.array(out),gap

    def examples(self,mask,hard,gap):
        ids=hard[mask&(hard>=0)]
        counts=[int(mask.sum()),len(ids),int((gap[ids]<=0.).sum())]
        if not len(ids):
            return None,None,counts
        y=self.y[ids]
        actual=(self.x[ids],tensor(y))
        # View 0 preserves the reply, 1 withholds a value, 2 explicitly accepts any value.
        x=torch.stack([self.edits[ids,0],self.edits[ids,2-y]],dim=1)
        targets=np.column_stack((y,1-y))
        pairs=(x.flatten(0,1)*(0.5**.5),tensor(targets.reshape(-1))*(0.5**.5))
        return actual,pairs,counts


class Test:
    def __init__(self,c,tasks,extra,mode):
        rows,x=extra
        fresh=(rows[:,0]==c)&(rows[:,6]==-1)
        self.pos=rows[fresh,:5]
        self.fresh=tensor(x[fresh])
        self.tasks=tasks
        self.mode=mode
        self.archive=np.stack([a.evidence(mode!="N")[1] for _,a,_,_ in tasks])
        self.candidates=[]
        self.masks=frozen_masks(c,mode)
        self.checks=[]
        for t,(_,arch,_,_) in enumerate(tasks):
            use=(rows[:,0]==c)&(rows[:,1]==t)&(rows[:,6]>=0)
            rr=rows[use].reshape(len(arch.rr),3,7)
            assert (rr[:,:,:6]==arch.rr[:,None,:6]).all() and (rr[:,:,6]==np.arange(3)).all()
            edits=tensor(x[use].reshape(len(rr),3,2048))
            self.candidates.append(Candidates(arch,edits,mode))
        for t,n in enumerate(FRESH):
            assert len(np.unique(self.pos[self.pos[:,1]==t,2]))==n
        self.oldpos=np.concatenate([test.rr[:,:5] for _,_,_,test in tasks])

    def flow(self,order,j):
        masks=self.masks[j]
        seq=[self.tasks[t] for t in order]
        bound=np.cumsum([0]+[len(v[3].rr) for v in seq])
        post=[]
        base_x,base_y,soft_x,soft_y=[],[],[],[]
        pair_history=[[],[],[]]
        replay=[]
        once=[]
        shifts=np.zeros((2,16))
        offset=tensor(np.zeros((5,2048)))
        previous=tensor(np.zeros(2048))
        stats=np.zeros((4,3,3),dtype=int)
        steps=np.zeros((4,5))
        interventions=np.zeros((4,2))
        for t,(fit,_,_,test) in enumerate(seq):
            if t>=4:
                s=t-4
                shifts+=self.archive[order[s],masks[0,s]].sum(0)
            coef=tensor(fit.training(fit.targets(np.stack((np.zeros(16),correction(shifts))),self.mode)))
            base_x.append(fit.x*coef[0,0,:,None])
            base_y.append(coef[0,1])
            soft_x.append(fit.x*coef[1,0,:,None])
            soft_y.append(coef[1,1])
            p=Prefix(torch.cat(base_x),torch.cat(base_y))
            if t<4:
                w=p.w[:,None].expand(-1,len(ARMS))
            else:
                cap=STEP_CAP*(p.w-previous).norm()
                cand=self.candidates[order[s]]
                hard,gap=cand.hardest(p.w)
                points=[]
                for k in range(3):
                    raw,pairs,stats[s,k]=cand.examples(masks[k,s],hard,gap)
                    points.append(raw)
                    if raw is not None:
                        pair_history[k].append(pairs)
                        if k==0:
                            replay.append(raw)
                            if t==4:
                                once.append(pairs)
                for k,which in enumerate((0,1,2,0,0)):
                    active=points[which] if k<4 or t==4 else None
                    offset[k],steps[s,k]=p.guide(offset[k],active,cap,k!=3)
                assert steps[s].max()<=float(cap)+1.e-9
                audit=self.checks if j%16==0 and t==7 else None
                a,b,d=[p.augment(v,audit) for v in pair_history]
                copy=p.augment(replay,audit)
                one=p.augment(once,audit)
                soft=plain(torch.cat(soft_x),torch.cat(soft_y))[0]
                w=torch.stack([p.w,a,p.w+offset[0],soft,copy,p.w+offset[3],b,d,
                               p.w+offset[1],p.w+offset[2],one,p.w+offset[4]],1)
                interventions[s]=torch.linalg.norm(w[:,1:3]-w[:,:1],dim=0).cpu().numpy()
                if t==4:
                    assert torch.allclose(w[:,1:3],w[:,10:12],atol=1.e-9,rtol=0.)
                    novel=(w[:,[0,10,11]].T@seq[5][3].x.T>=.5).cpu().numpy()
            post.append((w.T@test.x.T>=.5).cpu().numpy())
            previous=p.w
        final=(w.T@torch.cat([z[3].x for z in seq]).T>=.5).cpu().numpy()
        fresh=(w.T@self.fresh.T>=.5).cpu().numpy()
        post=np.concatenate(post,axis=1)
        assert (post[:,:bound[4]]==post[0,:bound[4]]).all()
        assert np.array_equal(post[:,bound[7]:],final[:,bound[7]:])
        if not stats[:,0,1].sum():
            assert torch.equal(w[:,0],w[:,1]) and torch.equal(w[:,0],w[:,2])
        novel=np.pad(novel,((0,0),(0,max(np.diff(bound))-novel.shape[1])))
        return dict(order=np.array(order),bound=bound,post=pack(post),final=pack(final),fresh=pack(fresh),
                    novel=pack(novel),stats=stats,steps=steps,norm=interventions,masks=masks,
                    w=w[:,:3].T.cpu().numpy())

@torch.no_grad()
def main():
    start=time.monotonic()
    assert torch.cuda.device_count()==1 and ROOT.name in ("trial135","trial136")
    gt=ROOT.name=="trial136"
    assert (ROOT/"events.npz").exists()==gt
    assert not any((ROOT/n).exists() for n in ("complete.json","inputs.json","local_ids.json","labels.json"))
    assert (CACHE/"exit1").read_text().strip()=="0"
    if gt:
        assert (ROOT.parent/"trial135"/"exit1").read_text().strip()=="0"
    else:
        assert not (ROOT.parent/"trial136"/"events.npz").exists()
    modes=["S","G"] if gt else ["N"]
    extra=read_new()
    groups=load(SOURCE,gt)
    meta=dict(modes=modes,device=torch.cuda.get_device_name(),arms=ARMS,checks=[],files=[])
    for c,tasks in enumerate(groups):
        for m in modes:
            engine=Test(c,tasks,extra,m)
            if m==modes[0]:
                np.savez(ROOT/f"pos{c}.npz",pos=engine.pos,old=engine.oldpos)
            out=[]
            for j,order in enumerate(orders()):
                out.append(engine.flow(order,j))
                if j%16==0:
                    print("block",c,modes.index(m),j,round(time.monotonic()-start,2),flush=True)
            assert engine.checks and max(engine.checks)<1.e-8
            meta["checks"].append(max(engine.checks))
            result={k:np.stack([r[k] for r in out]) for k in out[0]}
            assert all(np.isfinite(v).all() for v in result.values())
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
