"""Local only. Unseal the GT for scoring only after both checkpoints pass."""
import sys
import json
from pathlib import Path
import numpy as np
from settings import FRESH,PRIOR,SAME,OLD,DRAWS
from audit import HERE,OUT,PUBLIC,get,sealed,finished
sys.path.insert(0,str(HERE.parent/"phase137"))
from evaluate import answers,check
from select_rows import key

def natural(raw,truth,widths):
    hits=[]
    start=0
    for task in truth:
        end=start+sum(v.size for v in task)
        hits.append(check(raw[...,start:end],task,max(widths)))
        start=end
    assert start==raw.shape[-1]
    return np.stack(hits,axis=-2)


def score(item,c,fresh,prior,same,old):
    x,pos=item
    for name,labels,g,offset in (("fresh",fresh,-1,0),("prior",prior,-1,0),("same",same,c,0),("old",old,c,24)):
        assert np.array_equal(pos[name],[[g,t,i+offset,u,f] for t,task in enumerate(labels)
              for i,y in enumerate(task) for u,f in np.ndindex(y.shape)]),name
    record={k:x[k] for k in ("order","counts","trials","probe","positive","eligible")}
    record["fresh"]=natural(x["fresh"],fresh,FRESH)
    past=natural(x["prior"],prior,PRIOR)
    record["prior"]=past[:,:,:8,:max(PRIOR[:8])]
    record["extra"]=past[:,:,8:]
    record["same"]=natural(x["same"],same,SAME)
    history=np.zeros((64,2,3+DRAWS,8,max(OLD)),dtype=bool)
    near=np.zeros((64,4,2,3,max(OLD)),dtype=bool)
    for j,order in enumerate(x["order"]):
        b=x["bound"][j]
        for a,t in enumerate(order):
            section=slice(b[a],b[a+1])
            history[j,:,:,a]=check(np.stack((x["post"][j],x["final"][j]))[:, :, section],old[t],max(OLD))
            for s in range(4):
                if s<a<s+4:
                    near[j,s,:,a-s-1]=check(x["near"][j,s,:,section],old[t],max(OLD))
    record.update(post=history[:,0],final=history[:,1],near=near)
    prev=get(HERE.parent/"phase137"/"recorded"/f"N{c}.npz")
    for k in ("prior","extra","same","post","final"):
        assert np.array_equal(record[k][:,:2],prev["fresh" if k=="prior" else k][:,[0,2]])
    return record


def read(folder,k):
    return json.loads((folder/(k+".json")).read_text())


def main():
    items=sealed()
    src,hist,prev=(OUT.parent/f"phase{i}" for i in (131,134,137))
    all_ids=[(i,j) for folder,kind in ((src,"train_ids"),(src,"local_ids"),(hist,"local_ids"),
                 (prev,"local_ids"),(OUT,"local_ids")) for task in read(folder,kind) for i,j,*_ in task]
    assert len(set(all_ids))==len(all_ids)==384+448+370+254+sum(FRESH)
    a,b,d,x=[read(f,"inputs") for f in (src,hist,prev,OUT)]
    assert a["specs"]==b["specs"]==d["specs"]==x["specs"]
    seen={key(v) for g in a["groups"]+b["fresh"]+[d["fresh"]] for task in g for v in task}
    cases={key(v) for task in x["fresh"] for v in task}
    assert len(cases)==sum(FRESH) and seen.isdisjoint(cases)
    train_ops={t[0]["spec"] for g in a["groups"] for t in g}
    ops=[t[0]["spec"] for t in x["fresh"]]
    assert len(set(ops))==8 and train_ops.isdisjoint(ops)
    names=[".".join(x["specs"][k][u] for u in ("service","intent")) for k in ops]
    labels={}
    info={}
    for k,path,stream,widths,groups,offset in (("fresh",OUT,"fresh",FRESH,1,0),("prior",prev,"fresh",PRIOR,1,0),
                                             ("same",hist,"fresh",SAME,2,0),("old",src,"groups",OLD,2,24)):
        labels[k],info[k]=answers(path,stream,widths,groups,offset)
    PUBLIC.mkdir(exist_ok=True)
    for c,item in enumerate(items):
        result=score(item,c,labels["fresh"][0],labels["prior"][0],labels["same"][c],labels["old"][c])
        np.savez_compressed(PUBLIC/f"group{c}.npz",**result)
    info.update(names=names,distinct_conversations=len(all_ids),overlap_train_evaluation=0,
                operation_overlap_train_fresh=0,blind_first=True,reference_prediction_mismatches=0,
                verified=[{k:finished(n)[k] for k in ("clean","checks","arms","has_probe")} for n in (141,142)])
    (PUBLIC/"audit.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info)


if __name__=="__main__":
    main()
