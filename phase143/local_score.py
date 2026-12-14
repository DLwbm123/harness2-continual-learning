"""Offline evaluator. The model does not have this script or the scoring inputs."""
import json
import numpy as np
from review import HERE,OUT,PUB,job,PREV,POOLS,NAMES,get,sealed
from score import check,natural,answers,key


def read(path,kind):
    return json.loads((path/(kind+".json")).read_text())


def evaluate(item,c,truth):
    r,pos,_=item
    for name in ("new","fresh","prior","same","old"):
        group=c if name in ("same","old") else -1
        off=24 if name=="old" else 0
        rows=[[group,t,d+off,u,f] for t,task in enumerate(truth[name]) for d,y in enumerate(task)
              for u,f in np.ndindex(y.shape)]
        assert np.array_equal(pos[name],rows),name
    out={k:r[k] for k in ("order","counts","generation","probe","positive","trials","eligible")}
    for k in ("new","fresh","same"):
        out[k]=natural(r[k],truth[k],POOLS[k])
    prior=natural(r["prior"],truth["prior"],POOLS["prior"]+POOLS["extra"])
    out["prior"]=prior[:,:,:8,:max(POOLS["prior"])]
    out["extra"]=prior[:,:,8:]
    end=np.zeros((64,2,len(NAMES),8,32),bool)
    near=np.zeros((64,4,2,2,3,32),bool)
    for j,order in enumerate(r["order"]):
        b=r["bound"][j]
        for a,t in enumerate(order):
            span=slice(b[a],b[a+1])
            end[j,:,:,a]=check(np.stack([r[k][j,:,span] for k in ("post","final")]),truth["old"][t],32)
            for s in range(4):
                if s<a<s+4:
                    near[j,s,:,:,a-s-1]=check(r["near"][j,s,:,:,span],truth["old"][t],32)
    out.update(post=end[:,0],final=end[:,1],near=near)
    previous=get(HERE.parent/"phase140"/"recorded"/f"group{c}.npz")
    for k in POOLS:
        if k!="new":
            assert np.array_equal(out[k][:,[0,1,5]],previous[k][:,[0,1,2]])
    return out


def main():
    items=sealed()
    src,hist,prev=(OUT.parent/f"phase{i}" for i in (131,134,137))
    paths=[src,hist,prev,PREV,OUT]
    all_ids=[(i,j) for folder,kind in [(src,"train_ids")]+[(p,"local_ids") for p in paths]
             for task in read(folder,kind) for i,j,*_ in task]
    assert len(set(all_ids))==len(all_ids)==384+448+370+254+89+34
    a,b,d,x,u=[read(f,"inputs") for f in paths]
    assert a["specs"]==b["specs"]==d["specs"]==x["specs"]==u["specs"]
    seen={key(v) for group in a["groups"]+b["fresh"]+[d["fresh"],x["fresh"]] for task in group for v in task}
    new={key(v) for task in u["fresh"] for v in task}
    assert len(new)==34 and new.isdisjoint(seen)
    learned={t[0]["spec"] for g in a["groups"] for t in g}
    info={}
    for k,tasks in (("new",u["fresh"]),("fresh",x["fresh"]),("prior",d["fresh"][:8])):
        ids=[t[0]["spec"] for t in tasks]
        assert len(set(ids))==len(ids) and not learned.intersection(ids)
        info[k]=[".".join(a["specs"][i][n] for n in ("service","intent")) for i in ids]
    labels,scan={},{}
    for k,path,stream,widths,groups,offset in (
        ("new",OUT,"fresh",POOLS["new"],1,0),("fresh",PREV,"fresh",POOLS["fresh"],1,0),
        ("prior",prev,"fresh",POOLS["prior"]+POOLS["extra"],1,0),
        ("same",hist,"fresh",POOLS["same"],2,0),("old",src,"groups",POOLS["final"],2,24)):
        labels[k],scan[k]=answers(path,stream,widths,groups,offset)
    PUB.mkdir(exist_ok=True)
    for c,item in enumerate(items):
        truth={k:v[c if len(v)>1 else 0] for k,v in labels.items()}
        data=evaluate(item,c,truth)
        np.savez_compressed(PUB/f"group{c}.npz",**data)
        for k in ("fresh","new","prior","final"):
            sizes=np.array(POOLS[k])[data["order"]] if k=="final" else POOLS[k]
            print(c,k,np.round((100*data[k].sum(-1)/np.asarray(sizes).reshape(-1,1,len(POOLS[k]))).mean((0,2)),4))
    audit=dict(names=info,scan=scan,trained=384,distinct_dialogues=len(all_ids),
               training_eval_overlap=0,learning_operation_overlap=0,blind_sealed_first=True,
               reference_mismatches=0,bank=read(OUT/"143","bank_info"),usage=[x[2] for x in items],
               verified=[{k:job(n)[k] for k in ("checks","clean","arms","has_probe")} for n in (144,145)])
    (PUB/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(NAMES,scan)


if __name__=="__main__":
    main()
