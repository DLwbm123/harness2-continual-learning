"""Read only past operations at update time. Train blind policies before GT comparisons."""
from pathlib import Path
import json
import os
import subprocess
import time
import numpy as np
import torch

from prior import Prefix,ROOT,SOURCE,tensor,pack,read_new
from archive import Study,evidence
from transfer import neutral,labels,get_pairs,select
from signals import load
from schedule import orders
from grammar import destinations
from config import BLIND,SUP,NEW

BANK=ROOT.parent/"trial143"
BLIND_RUN=ROOT.parent/"trial144"
SUP_RUN=ROOT.parent/"trial145"


class Bank:
    def __init__(self):
        with np.load(BANK/"index.npz",allow_pickle=False) as z:
            rr=z["rows"]
        with np.load(BANK/"bank.npz",allow_pickle=False) as z:
            table=z["rows"]
            y=z["targets"]
        # This file contains training and exam schemas. Access only the training blocks.
        data=json.loads((BANK/"inputs.json").read_text())
        self.tasks=[[data["train"][str(k)] for k in seq] for seq in data["tasks"]]
        del data
        self.mapping={tuple(row[:6]):row[6:] for row in table}
        assert len(self.mapping)==len(table)
        assert not y[table[:,6]].any() and y[table[:,7]].all()
        use=rr[:,0]==-2
        assert np.array_equal(rr[use,2],np.arange(len(y))) and use[:len(y)].all()
        assert (rr[~use,0]==-1).all()
        parts=[]
        for m in json.loads((BANK/"complete.json").read_text())["parts"]:
            assert m["k"]==0
            with np.load(BANK/f"part0_{m['i']:05d}.npz",allow_pickle=False) as f:
                assert json.loads(str(f["meta"]))==m
                parts.append(f["x"])
        a=np.concatenate(parts)
        assert a.shape==(len(rr),2048) and np.allclose((a*a).sum(1),1.,atol=1.e-4)
        self.x=tensor(a[use])
        self.extra=tensor(a[~use])
        self.pos=rr[~use,:5]
        for t,n in enumerate(NEW):
            assert set(self.pos[self.pos[:,1]==t,2])==set(range(n))

    def scene(self,c,order,s):
        src=order[s]
        between=order[s+1:s+4]
        targets=destinations(self.tasks[c],src,between)
        assert len(set(targets))==2 and set(targets)<=set(between) and src not in targets
        return targets

    def sample(self,c,src,k,targets,generic,y):
        entries=np.stack([self.mapping[c,src,k,u,generic,style]
                          for u in targets for style in (0,1)])
        assert (entries[:,6]==y).all()
        ids=entries[:,:2].ravel()
        weight=1./np.sqrt(len(ids))
        return (self.x[ids]*weight,tensor(np.arange(len(ids))%2)*weight),entries


def hit(rows,w):
    # On generated pairs only. Neither this metric nor the audit affects training.
    if not rows:
        return 0
    x=torch.cat([v[0]/(len(v[1])**-.5) for v in rows])
    a=(x@w>=.5).reshape(-1,2)
    return int((~a[:,0]&a[:,1]).sum().item())


def flow(engine,order,j,ref,supervised,bank,features,checks):
    c=engine.c
    trained=supervised is not None
    seq=[engine.tasks[t] for t in order]
    n=len(SUP if trained else BLIND)
    study_arm=2 if trained else 4
    history=[[] for _ in range(n)]
    out=dict(order=np.asarray(order),bound=np.cumsum([0]+[len(z[3].rr) for z in seq]),
             counts=np.zeros((4,n),int),chosen=np.zeros((4,n,8),bool),
             scene=np.zeros((4,2),int),generation=np.zeros((4,10),int),
             near=np.zeros((4,2,len(engine.prev.oldpos)),bool))
    if trained:
        out["table"]=np.full((4,256,3),-1,dtype=np.int16)
        target,old_gt=supervised
    old_x=torch.cat([z[3].x for z in seq])
    hx,hy,post=[],[],[]
    for t,(fit,_,_,test) in enumerate(seq):
        wt,y=tensor(fit.training(fit.targets(np.zeros((1,16)),"N"))[0])
        hx.append(fit.x*wt[:,None])
        hy.append(y)
        p=Prefix(torch.cat(hx),torch.cat(hy))
        audit=checks if j%16==0 and t>=4 else None
        if t>=4:
            s=t-4
            src=order[s]
            log=ref["log"][j,s]
            cand=engine.prev.candidates[src]
            old=get_pairs(cand,log)
            dest=bank.scene(c,order,s)
            out["scene"][s]=dest
            previous=p.augment(history[study_arm])
            rows={}
            info={}
            plain={}
            local={}
            for i in old:
                k,ys=log[i,:2]
                rows[i],info[i]=bank.sample(c,src,k,dest,0,ys)
                plain[i],_=bank.sample(c,src,k,dest,1,ys)
                if not trained:
                    local[i],_=bank.sample(c,src,k,[src],0,ys)
            if trained:
                probes=[(seq[h][2],target[order[h]]) for h in range(s+1,t)]
                ranks=ref["priority"][j,s]
                original,chk,_,_=select(p,history[0],old,ranks,probes,audit)
                assert np.array_equal(chk,old_gt["table"][j,s])
                assert set(original[0])==set(np.flatnonzero(old_gt["chosen"][j,s,0]))
                choices,table,before,after=select(p,history[2],rows,ranks,probes,audit)
                out["table"][s]=table
                assert torch.allclose(before,previous,rtol=0,atol=1.e-9)
                use=[original[0],original[0],choices[0]]
                recipes=[old,rows,rows]
            else:
                pick=tuple(i for i in old if ref["mask"][j,s,i])
                use=[(),pick,pick,pick,pick]
                recipes=[{},old,local,plain,rows]
            for a,sub in enumerate(use):
                history[a].extend(recipes[a][i] for i in sub)
                out["counts"][s,a]=len(sub)
                for i in sub:
                    out["chosen"][s,a,i]=True
        w=torch.stack([p.augment(h,audit) for h in history],dim=1)
        if t>=4:
            current=w[:,study_arm]
            if trained:
                assert torch.allclose(current,after,atol=1.e-9,rtol=0)
            lo,hi=out["bound"][[s+1,t]]
            out["near"][s,:,lo:hi]=(torch.stack([previous,current])@old_x[lo:hi].T>=.5).cpu().numpy()
            select_ids=use[study_arm]
            if select_ids:
                add=[rows[i] for i in select_ids]
                a=np.concatenate([info[i] for i in select_ids])
                changed=sum(not torch.equal(plain[i][0],rows[i][0]) for i in select_ids)
                out["generation"][s]=[len(add),len(a),int(a[:,2].sum()),int((a[:,3]>0).sum()),
                    int(a[:,4].sum()),int(a[:,5].sum()),changed,hit(add,previous),hit(add,current),
                    int(a[:,7].sum())]
            else:
                assert torch.allclose(previous,current,rtol=0,atol=1.e-9)
        post.append((w.T@test.x.T>=.5).cpu().numpy())
    out["near"]=pack(out["near"])
    out.update(w=w.T.cpu().numpy(),post=pack(np.concatenate(post,axis=1)),
               final=pack((w.T@old_x.T>=.5).cpu().numpy()))
    for k,x in (("new",bank.extra),("fresh",features),("prior",engine.x),("same",engine.prev.fresh)):
        out[k]=pack((w.T@x.T>=.5).cpu().numpy())
    return out

def load_subset(path,keys):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in keys}


@torch.no_grad()
def main():
    start=time.monotonic()
    trained=ROOT==SUP_RUN
    assert ROOT in (BLIND_RUN,SUP_RUN) and torch.cuda.device_count()==1
    assert (ROOT/"probe.npz").exists()==trained
    assert not any((ROOT/file).exists() for file in ("inputs.json","events.npz","labels.json",
                                                        "local_ids.json","complete.json"))
    for folder in (BANK,ROOT.parent/"trial141",BLIND_RUN if trained else SOURCE):
        assert (folder/"exit1").read_text().strip()=="0"
    meta=dict(arms=SUP if trained else BLIND,has_probe=trained,checks=[],device=torch.cuda.get_device_name())
    groups=load(SOURCE,False)
    bank=Bank()
    positions,features=neutral()
    previous,extra=read_new(),evidence()
    for c,tasks in enumerate(groups):
        engine=Study(c,tasks,previous,extra,"N")
        np.savez(ROOT/f"pos{c}.npz",old=engine.prev.oldpos,prior=engine.pos,
                 same=engine.prev.pos,fresh=positions,new=bank.pos)
        keys=("order","log","priority","mask")
        compare=("w","fresh","prior","same","post","final")
        ref=load_subset(ROOT.parent/"trial141"/f"out{c}.npz",keys if trained else keys+compare)
        assert np.array_equal(ref["order"],list(orders()))
        assert np.array_equal(ref["mask"],engine.prev.masks[:,0])
        if trained:
            base=load_subset(ROOT.parent/"trial142"/f"out{c}.npz",("table","chosen")+compare)
            super_data=labels(tasks,c),base
        else:
            base=ref
            super_data=None
        records=[]
        checks=[]
        for j,order in enumerate(orders()):
            records.append(flow(engine,order,j,ref,super_data,bank,features,checks))
            if j%16==0:
                print("block",c,j,round(time.monotonic()-start,2),flush=True)
        assert checks and max(checks)<1.e-8
        meta["checks"].append(max(checks))
        out={k:np.stack([row[k] for row in records]) for k in records[0]}
        assert all(np.isfinite(v).all() for v in out.values())
        end=1 if trained else 2
        for k in compare:
            a,b=out[k][:,:end],base[k][:,:end]
            assert (np.allclose(a,b,atol=1.e-8,rtol=0) if k=="w" else np.array_equal(a,b)),k
        np.savez_compressed(ROOT/f"out{c}.npz",**out)
    subprocess.run(["python","-B","isolate.py"],cwd=ROOT,check=True,
                   env={**os.environ,"CUDA_VISIBLE_DEVICES":""})
    meta.update(clean=json.loads((ROOT/"clean.json").read_text()),seconds=time.monotonic()-start,
                peak=torch.cuda.max_memory_allocated(),sealed=time.time())
    (ROOT/"complete.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
