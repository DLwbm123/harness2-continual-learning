"""Use old summaries at learning and/or inference. No scoring answers are read here."""
from functools import lru_cache
from pathlib import Path
import json
import os
import subprocess
import time
import numpy as np
import torch
from schedule import orders
from signals import load, make_rules

HERE = Path(__file__).resolve().parent
FORWARD = HERE.parent/"trial128"


def pack(x):
    return np.packbits(x,axis=-1,bitorder="little")


def regress(blocks):
    z=torch.cat(blocks)
    x=z[:,:-1].contiguous()
    a=x@x.T
    a.diagonal().add_(.01)
    return (x.T@torch.cholesky_solve(z[:,-1:].contiguous(),torch.linalg.cholesky(a)))[:,0]


def flow(tasks,order,mode):
    stream=[tasks[t] for t in order]
    sizes=[len(t[2].rr) for t in stream]
    bound=np.cumsum([0]+sizes)
    history,train,tables,effects=[],[],[],[]
    for fit,archive,test in stream:
        table=make_rules(history)
        tables.append(table)
        mass=[fit.targets(delta,mode) for delta in table]
        train.append([fit.student(p) for p in mass])
        tv=.5*np.abs(mass[1]-mass[0]).sum(1)
        changes=(mass[1].argmax(1)!=mass[0].argmax(1))
        effects.append([len(tv),int((tv>1.e-10).sum()),tv.sum(),int(changes.sum())])
        history.append(archive.evidence(mode!="N"))
    assert effects[0][1:]==[0,0,0]
    assert not np.any(tables[0])
    if mode=="pure":
        assert all(x[1]==0 for x in effects)

    @lru_cache(None)
    def weights(end,arm=0,only=-1):
        assert end>=0 and only<=end
        return regress([train[i][arm if only<0 or only==i else 0] for i in range(end+1)])

    xs=[t[2].x for t in stream]
    def paired(i,end):
        raw=torch.stack([weights(end),weights(end,1)])
        p=(raw@xs[i].T).cpu().numpy().clip(0,1)
        shift=tables[i][1,stream[i][2].group]
        return np.stack([p[0],p[0]+shift,p[1],p[1]+shift])>=.5
    post=np.concatenate([paired(i,i) for i in range(8)],axis=1)
    final=np.concatenate([paired(i,7) for i in range(8)],axis=1)
    assert (post[:,:sizes[0]]==post[0,:sizes[0]]).all()
    assert np.array_equal(final[:,:sizes[0]:][::2],final[:,:sizes[0]:][1::2])
    assert np.array_equal(post[:,bound[7]:],final[:,bound[7]:])
    if mode=="pure":
        for a in [post,final]:
            assert np.array_equal(a[:2],a[2:])
    xx=torch.cat(xs)
    diag=(torch.stack([weights(7,a) for a in range(2,6)])@xx.T>=.5).cpu().numpy()
    # Only one task receives the intervention. Every subsequent update is ordinary.
    once=np.zeros((4,4,2,max(sizes)),dtype=bool)
    prior=np.zeros((4,2,bound[-1]),dtype=bool)
    for s in range(1,5):
        for h,(end,target) in enumerate([(s,s),(s+3,s),(7,s),(s,s+1)]):
            w=torch.stack([weights(end),weights(end,1,s)])
            y=(w@xs[target].T>=.5).cpu().numpy()
            once[s-1,h,:,:sizes[target]]=y
            if h==2:
                assert np.array_equal(y[0],final[0,bound[s]:bound[s+1]])
                prior[s-1,:,:bound[s]]=(w@xx[:bound[s]].T>=.5).cpu().numpy()
        assert np.array_equal(once[s-1,0,0,:sizes[s]],post[0,bound[s]:bound[s+1]])
    wfinal=torch.stack([weights(7),weights(7,1)]).cpu().numpy()
    weights.cache_clear()
    return dict(order=np.array(order),bound=bound,post=pack(post),final=pack(final),controls=pack(diag),
                single=pack(once),prior=pack(prior),effects=np.array(effects),rules=np.array(tables),w=wfinal)


@torch.no_grad()
def main():
    start=time.monotonic()
    stage=HERE.name
    assert torch.cuda.device_count()==1 and not (HERE/"complete.json").exists()
    assert stage in ("trial129","trial130") and (FORWARD/"exit1").read_text().strip()=="0"
    gt=stage=="trial130"
    assert (HERE/"events.npz").exists()==gt
    assert not any((HERE/x).exists() for x in ["local_ids.json","train_ids.json","labels.json","inputs.json"])
    if gt:
        assert (HERE.parent/"trial129"/"exit1").read_text().strip()=="0"
    else:
        assert not (HERE.parent/"trial130"/"events.npz").exists()
    modes=["G","S","pure"] if gt else ["N"]
    groups=load(FORWARD,gt)
    print("ready",len(groups),len(modes),flush=True)
    for c,tasks in enumerate(groups):
        pos=np.concatenate([t[2].rr[:,:5] for t in tasks])
        np.savez(HERE/f"pos{c}.npz",pos=pos)
        for m in modes:
            out=[]
            for j,order in enumerate(orders()):
                out.append(flow(tasks,order,m))
                if j%16==0:
                    print("block",c,modes.index(m),j,round(time.monotonic()-start,2),flush=True)
            result={k:np.stack([r[k] for r in out]) for k in out[0]}
            assert all(np.isfinite(v).all() for v in result.values())
            assert result["w"].shape==(64,2,2048)
            np.savez_compressed(HERE/f"out{m}{c}.npz",**result)
    # New CPU process, no GPU state or teacher module.
    subprocess.run(["python","-B","isolate.py"],cwd=HERE,check=True,
                   env={**os.environ,"CUDA_VISIBLE_DEVICES":""})
    clean=json.loads((HERE/"clean.json").read_text())
    meta=dict(modes=modes,clean=clean,seconds=time.monotonic()-start,
              peak=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name(),sealed=time.time())
    (HERE/"complete.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
