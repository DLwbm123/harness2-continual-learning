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
from earlier import Bank,hit,load_subset
from config import BLIND,SUP,TEST

BANK=ROOT.parent/"trial146"
BLIND_RUN=ROOT.parent/"trial147"
SUP_RUN=ROOT.parent/"trial148"


class Relations:
    def __init__(self):
        with np.load(BANK/"index.npz",allow_pickle=False) as z:
            rr=z["rows"]
        with np.load(BANK/"bank.npz",allow_pickle=False) as z:
            table=z["rows"]
            y=z["targets"]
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
        for t,n in enumerate(TEST):
            assert set(self.pos[self.pos[:,1]==t,2])==set(range(n))

    def rows(self,c,t,k,y,control):
        a=np.stack([self.mapping[c,t,k,u,h,control] for u in (0,1) for h in (0,1)])
        assert (a[:,5]==y).all() and (a[:,2:]==a[:1,2:]).all()
        assert len(set(a[:,:2].ravel().tolist()))==8
        z=self.x[a[:,:2].ravel()]
        return (z/np.sqrt(8.),tensor(np.arange(8)%2)/np.sqrt(8.)),a[0,2:]


def flow(engine,order,j,ref,supervised,bank,rel,features,checks):
    c=engine.c
    trained=supervised is not None
    seq=[engine.tasks[t] for t in order]
    n=len(SUP if trained else BLIND)
    study_arm=2 if trained else 6
    history=[[] for _ in range(n)]
    out=dict(order=np.asarray(order),bound=np.cumsum([0]+[len(z[3].rr) for z in seq]),
             counts=np.zeros((4,n),int),chosen=np.zeros((4,n,8),bool),
             eligible=np.zeros((4,8),bool),generation=np.zeros((4,8),int),
             near=np.zeros((4,2,len(engine.prev.oldpos)),bool))
    if trained:
        out["table"]=np.full((4,256,3),-1,dtype=np.int16)
        target=supervised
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
            scene=bank.scene(c,order,s)
            legacy={}
            rules={}
            neutral={}
            meta={}
            for i in old:
                k,ys=log[i,:2]
                if not trained:
                    legacy[i],_=bank.sample(c,src,k,scene,0,ys)
                if (c,src,k,0,0,0) in rel.mapping:
                    rules[i],meta[i]=rel.rows(c,src,k,ys,0)
                    neutral[i],_=rel.rows(c,src,k,ys,1)
                    out["eligible"][s,i]=True
            previous=p.augment(history[study_arm])
            if trained:
                probes=[(seq[h][2],target[order[h]]) for h in range(s+1,t)]
                ranks=ref["priority"][j,s]
                choices,table,before,after=select(p,history[2],rules,ranks,probes,audit)
                out["table"][s]=table
                assert torch.allclose(before,previous,rtol=0,atol=1.e-9)
                use=[choices[0]]*3
                recipes=[old,neutral,rules]
            else:
                all_old=tuple(i for i in old if ref["mask"][j,s,i])
                keep=tuple(i for i in all_old if i in rules)
                direct=tuple(i for i in keep if meta[i][0])
                use=[(),all_old,all_old,keep,keep,keep,keep,direct]
                recipes=[{},old,legacy,old,legacy,neutral,rules,rules]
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
            ids=use[study_arm]
            if ids:
                pairs=[rules[i] for i in ids]
                tally=np.stack([meta[i] for i in ids]).sum(0)
                out["generation"][s]=[len(ids),*tally,hit(pairs,previous),hit(pairs,current),
                                      hit(pairs,w[:,study_arm-1])]
            else:
                assert torch.allclose(previous,current,rtol=0,atol=1.e-9)
        post.append((w.T@test.x.T>=.5).cpu().numpy())
    out["near"]=pack(out["near"])
    out.update(w=w.T.cpu().numpy(),post=pack(np.concatenate(post,axis=1)),
               final=pack((w.T@old_x.T>=.5).cpu().numpy()))
    for k,x in (("second",rel.extra),("new",bank.extra),("fresh",features),("prior",engine.x),("same",engine.prev.fresh)):
        out[k]=pack((w.T@x.T>=.5).cpu().numpy())
    return out
@torch.no_grad()
def main():
    start=time.monotonic()
    trained=ROOT==SUP_RUN
    assert ROOT in (BLIND_RUN,SUP_RUN) and torch.cuda.device_count()==1
    assert (ROOT/"probe.npz").exists()==trained
    assert not any((ROOT/file).exists() for file in ("inputs.json","events.npz","labels.json",
                                                        "local_ids.json","complete.json"))
    for folder in (BANK,ROOT.parent/"trial143",ROOT.parent/"trial141",BLIND_RUN if trained else SOURCE):
        assert (folder/"exit1").read_text().strip()=="0"
    meta=dict(arms=SUP if trained else BLIND,has_probe=trained,checks=[],device=torch.cuda.get_device_name())
    groups=load(SOURCE,False)
    bank=Bank()
    rel=Relations()
    positions,features=neutral()
    previous,extra=read_new(),evidence()
    for c,tasks in enumerate(groups):
        engine=Study(c,tasks,previous,extra,"N")
        np.savez(ROOT/f"pos{c}.npz",old=engine.prev.oldpos,prior=engine.pos,
                 same=engine.prev.pos,fresh=positions,new=bank.pos,second=rel.pos)
        ref=load_subset(ROOT.parent/"trial141"/f"out{c}.npz",("order","log","priority","mask"))
        assert np.array_equal(ref["order"],list(orders()))
        assert np.array_equal(ref["mask"],engine.prev.masks[:,0])
        super_data=labels(tasks,c) if trained else None
        records=[]
        checks=[]
        for j,order in enumerate(orders()):
            records.append(flow(engine,order,j,ref,super_data,bank,rel,features,checks))
            if j%16==0:
                print("block",c,j,round(time.monotonic()-start,2),flush=True)
        assert checks and max(checks)<1.e-8
        meta["checks"].append(max(checks))
        out={k:np.stack([row[k] for row in records]) for k in records[0]}
        assert all(np.isfinite(v).all() for v in out.values())
        if not trained:
            compare=("w","new","fresh","prior","same","post","final")
            base=load_subset(ROOT.parent/"trial144"/f"out{c}.npz",compare)
            for k in compare:
                a,b=out[k][:,:3],base[k][:,[0,1,4]]
                assert (np.allclose(a,b,atol=1.e-8,rtol=0) if k=="w" else np.array_equal(a,b)),k
        else:
            assert (out["counts"]==out["counts"][:,:,:1]).all()
        np.savez_compressed(ROOT/f"out{c}.npz",**out)
    subprocess.run(["python","-B","isolate.py"],cwd=ROOT,check=True,
                   env={**os.environ,"CUDA_VISIBLE_DEVICES":""})
    meta.update(clean=json.loads((ROOT/"clean.json").read_text()),seconds=time.monotonic()-start,
                peak=torch.cuda.max_memory_allocated(),sealed=time.time())
    (ROOT/"complete.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
