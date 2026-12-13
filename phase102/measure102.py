"""Offline aligned native and cached score comparisons, with trial-level controls."""
from plan102 import *
from material102 import samples,targets
from measure101 import trends,contrast
import numpy as np
import json
import sys
import shutil


def score(path, seeds, reference=None, cached=None, arm=0):
    y=targets()
    truth=np.asarray(y[N:])
    H=len(seeds)
    a=np.full((2,H,G,G,4),np.nan)
    last=np.full((2,H,G-1,G),np.nan)
    switches=np.zeros((2,G,2),dtype=np.int64)
    same=np.zeros((5,2),dtype=np.int64)
    n=0
    transposed=0
    rows=iter([json.loads(r) for r in (path/"decisions.jsonl").read_text().splitlines()])
    lookup=None if reference is None else iter([json.loads(q) for q in reference.read_text().splitlines()])
    for rep,seed in enumerate(seeds):
        ids=samples(y,rep)
        predictions=None if cached is None else np.load(cached/f"series{rep}.npz",allow_pickle=False)["pred"]
        for roll in range(G):
            s,r,block=next(rows)
            assert (s,r,len(block))==(seed,roll,G)
            for h,d in enumerate(rotate(mix(seed),roll)):
                entry=block[h]
                v=np.asarray(entry["p"])
                assert v.shape==(4,2,PER) and v.min()>=0 and v.max()<K
                if lookup is not None:
                    for j,selected in enumerate(entry["chosen"]):
                        ss,rr,step,record,_=next(lookup)
                        assert [ss,rr,step]==[seed,roll,3*h+j]
                        assert selected==record["pick"]
                if predictions is not None:
                    z=predictions[roll,3*h:3*h+4,arm][:,ids[d]]
                    transposed+=int((v[:,1]!=z).sum())
                ok=v==truth[ids[d]]
                a[:,rep,h,d]=ok.mean(-1).T
                same[:4,0]+=(v[:,0]==v[:,1]).sum(1)
                same[:4,1]+=PER
                n+=4*PER
                if h==G-1:
                    assert "last" not in entry
                else:
                    end=np.asarray(entry["last"])
                    assert end.shape==(2,PER) and end.min()>=0 and end.max()<K
                    if predictions is not None:
                        transposed+=int((end[1]!=predictions[roll,-1,arm,ids[d]]).sum())
                    complete=(end==truth[ids[d]])
                    last[:,rep,h,d]=complete.mean(-1)
                    switches[:,d,0]+=(ok[3] & ~complete).sum(1)
                    switches[:,d,1]+=(complete & ~ok[3]).sum(1)
                    same[4]+=[int((end[0]==end[1]).sum()),PER]
                    n+=PER
    assert next(rows,None) is None and (lookup is None or next(lookup,None) is None)
    assert np.isfinite(a).all() and np.isfinite(last).all()
    raw=json.loads((path/"complete.json").read_text())
    assert sum(q["n"] for q in raw["parts"])==int(same[:,1].sum())==n
    summary=dict(deployments=n,identical=int(same[:,0].sum()),by_step=same.tolist(),
                 different_from_reference_cache=transposed if cached else None,
                 selection_verified=lookup is not None,arms={})
    for j,name in enumerate(("native","matrix")):
        stats=trends(a[j])
        before=a[j,:,:-1,:,-1]
        delta=contrast((last[j]-before).mean(1))
        stats.update(final_minus_first=delta,passed_retention=delta["interval"][1]>=-.01,
                 early=before.mean((0,1)).tolist(),late=last[j].mean((0,1)).tolist(),
                 lost_recovered=switches[j].sum(0).tolist(),per_domain=switches[j].tolist(),
                 by_lag=[contrast(last[j,:,h]-before[:,h]) for h in range(G-2,-1,-1)])
        stats["negative_all"]=bool(stats["effects"]["L"]["long_short"]["interval"][2]<0
                             and stats["effects"]["L"]["slope"]["interval"][2]<0
                             and delta["interval"][2]<0)
        summary["arms"][name]=stats
    summary["native_minus_matrix"]=[contrast(x) for x in (a[0]-a[1]).mean(1).transpose(2,0,1)]
    return summary


def run(here,seeds,reference=None,cached=None,arm=0,extra=None):
    replay=sys.argv[1:]==["replay"]
    assert replay or not sys.argv[1:]
    out=here/"recorded"
    path=out if replay else ROOT/"runs"/here.name
    d=score(path,seeds,reference,cached,arm)
    if extra:
        d["extra"]=extra(path)
    if replay:
        assert d==json.loads((path/"summary.json").read_text())
    else:
        out.mkdir(exist_ok=True)
        for key in ("decisions.jsonl","complete.json"):
            shutil.copyfile(path/key,out/key)
        (out/"summary.json").write_text(json.dumps(d,indent=1,allow_nan=False)+"\n")
    print("recorded" if not replay else "replayed",d["identical"],d["deployments"],d["different_from_reference_cache"])
    for name,s in d["arms"].items():
        print(name,"acceleration",s["passed_speed"],"retention",s["passed_retention"],"negative_all",s["negative_all"])
        for label in ("M","L","8","32","128"):
            print(label,*[np.round(np.asarray(s["effects"][label][k]["interval"])*100,3).tolist()
                        for k in ("long_short","slope","long_reset")])
        print("BWT",np.round(100*np.asarray(s["final_minus_first"]["interval"]),3),
              "lost/recovered",s["lost_recovered"])


if __name__=="__main__":
    base=stage(101)/"recorded"
    run(HERE,SEEDS,base/"decisions.jsonl",base)
