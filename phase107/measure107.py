"""Reconstruct the routed output and check every acquisition and native prediction pair."""
from plan107 import *
from material102 import samples,targets,stream
from measure102 import run
import shutil
from measure101 import matrices
import json
import numpy as np


def extra(path):
    y=targets()
    entries=iter([json.loads(q) for q in (path/"decisions.jsonl").read_text().splitlines()])
    changes=np.zeros((2,2),dtype="int64")
    # The extra trace records the contemporaneous packed and individual score orderings.
    filename=path/"trace107.json"
    trace=json.loads(filename.read_text()) if filename.exists() else dict(checked=0,rows=[])
    audited=iter(trace["rows"])
    measured=[]
    def series():
        for rep,s in enumerate(SEEDS):
            z=np.load(path/f"series{rep}.npz",allow_pickle=False)
            pred,which,local=(z[k] for k in ("pred","which","active"))
            assert which.shape==(G,31,4,D) and (which[:,0]==255).all()
            assert local.shape==(G,30,D)
            blocks=stream(s,y)
            checks=samples(y,rep)
            for r in range(G):
                seed,roll,rows=next(entries)
                assert [seed,roll]==[s,r]
                for h,d in enumerate(rotate(mix(s),r)):
                    e=rows[h]
                    ids=checks[d]
                    for j,(p,b) in enumerate(zip(e["chosen"],blocks[(h+r)%G],strict=True)):
                        assert {b["ids"][i] for i in p}==set(b["priority"][:len(b["ids"])//5])
                        t=3*h+j+1
                        assigned=which[r,t]
                        assert assigned.max()<=h
                        loc=np.minimum((assigned.astype(int)+1)*3,t)-1
                        alone=local[r,loc,np.arange(D)]
                        called=pred[r,t,[0,4,5,6]]
                        for lane,i in zip(*np.nonzero(alone!=called),strict=True):
                            record=next(audited,None)
                            assert record is not None,"A second multiplication requires an explicit trace"
                            check=[rep,r,t,int(lane),int(i),int(assigned[lane,i]),int(alone[lane,i]),int(called[lane,i])]
                            assert record[:8]==check
                            bare,stacked,ref=record[8:]
                            assert np.isfinite(record[8:]).all() and bare[0]>=bare[1] and stacked[1]>=stacked[0]
                            measured.append([*check,max(abs(y-x) for y,x in zip(bare,stacked,strict=True))])
                    if h==G-1:
                        continue
                    changed=which[r,3*h+3,0,ids]!=which[r,-1,0,ids]
                    different=np.asarray(e["p"][3][0])!=e["last"][0]
                    np.add.at(changes,(changed.astype(int),different.astype(int)),1)
            yield pred
    out=matrices(series(),[mix(s) for s in SEEDS],None,y,ARMS)
    assert next(entries,None) is None and changes.sum()==len(SEEDS)*G*(G-1)*PER
    assert next(audited,None) is None
    assert not measured or trace["checked"]==2*30*4*D
    out.update(queries_verified=True,changed_route_by_changed_answer=changes.tolist(),
               numeric_trace=dict(total=len(SEEDS)*G*30*4*D,detected=len(measured),
                          rerun=trace["checked"],rows=len({a[4] for a in measured}),
                          largest=max([a[-1] for a in measured],default=0.)))
    return out


if __name__=="__main__":
    path=HERE/"recorded" if sys.argv[1:] else ROOT/"runs"/HERE.name
    run(HERE,SEEDS,cached=path,extra=extra)
    if not sys.argv[1:]:
        for file in [*path.glob("series*.npz"),*path.glob("trace107.json")]:
            shutil.copyfile(file,HERE/"recorded"/file.name)
