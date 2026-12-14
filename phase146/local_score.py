"""Offline evaluator. The model does not have this script or the scoring inputs."""
import json
import numpy as np
from validate import HERE,OUT,PUB,job,PREV,POOLS,NAMES,get,sealed
from split import relations
from score import check,natural,answers,key


def read(path,kind):
    return json.loads((path/(kind+".json")).read_text())


def read_second(data):
    from collections import defaultdict,Counter
    from split import read as raw,relations
    queue=defaultdict(list)
    y=[[None for _ in b] for b in data["cases"]]
    pairs=[relations(data["exam"][str(task[0]["spec"])]) for task in data["cases"]]
    scan=Counter()
    for t,b in enumerate(read(OUT,"local_ids")):
        assert len(b)==22
        for i,(shard,j,spec,start) in enumerate(b):
            queue[shard].append((j,spec,start,t,i))
    for shard,b in queue.items():
        docs=raw(f"dialogues_{shard:03d}")
        for j,spec,start,t,i in b:
            query=data["cases"][t][i]
            schema=data["exam"][str(spec)]
            assert spec==query["spec"]
            turns=docs[j]["turns"]
            labels=[]
            for v,(prev,now) in enumerate(query["turns"]):
                u=start+2*v
                assert now==turns[u]["utterance"][:700] and prev==turns[u-1]["utterance"][:700]
                frames=[f for f in turns[u]["frames"] if f["service"]==schema["service"]]
                assert len(frames)==1
                values=frames[0]["state"]["slot_values"]
                labels.append([bool(values.get(k)) for k,_ in schema["fields"]])
            z=y[t][i]=np.asarray(labels,bool)
            scan.update(dialogues=1,fields_by_turn=z.size,turns=len(z),terminal_mismatch=int(not z[-1].all()),
                        not_monotone=int((z[:-1]&~z[1:]).any()),first_turn_any=int(z[0].any()),
                        with_one_role=int(any((z[:,a]!=z[:,b]).any() for a,b in pairs[t])))
    return [y],dict(scan),pairs


def paired_errors(raw,truth,pairs):
    # Per operation, count cases with exactly one side provided. Score both sides.
    errors=np.zeros((len(NAMES),len(truth),3),int)
    flips=[]
    start=0
    for t,task in enumerate(truth):
        for y in task:
            stop=start+y.size
            states=np.maximum.accumulate(raw[...,start:stop].reshape(64,len(NAMES),*y.shape),axis=2)
            correct=(states==y).all(axis=(2,3))
            for a,b in pairs[t]:
                for yes,no in ((a,b),(b,a)):
                    use=y[:,yes]&~y[:,no]
                    errors[:,t,0]+=states[:,:,use,no].sum((0,2))
                    errors[:,t,1]+=(~states[:,:,use,yes]).sum((0,2))
                    errors[:,t,2]+=64*use.sum()
            for i in (6,10):
                diff=correct[:,i]!=correct[:,0]
                if diff.any():
                    relevant={v for pair in pairs[t] for v in pair}
                    changed=(states[diff,i]!=states[diff,0]).any(axis=1)
                    flips.append(dict(task=t,arm=NAMES[i],gains=int((diff&correct[:,i]).sum()),
                        losses=int((diff&~correct[:,i]).sum()),
                        changes_on_paired_fields=int(changed[:,sorted(relevant)].any(-1).sum())))
            start=stop
    assert start==raw.shape[-1]
    return errors,flips


def evaluate(item,c,truth):
    r,pos,_=item
    for name in ("second","new","fresh","prior","same","old"):
        group=c if name in ("same","old") else -1
        off=24 if name=="old" else 0
        rows=[[group,t,d+off,u,f] for t,task in enumerate(truth[name]) for d,y in enumerate(task)
              for u,f in np.ndindex(y.shape)]
        assert np.array_equal(pos[name],rows),name
    out={k:r[k] for k in ("order","counts","generation","probe","positive","trials","eligible")}
    for k in ("second","new","fresh","same"):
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
    previous=get(HERE.parent/"phase143"/"recorded"/f"group{c}.npz")
    for k in POOLS:
        if k!="second":
            assert np.array_equal(out[k][:,:3],previous[k][:,[0,1,4]])
    return out


def main():
    items=sealed()
    src,hist,prev=(OUT.parent/f"phase{i}" for i in (131,134,137))
    last=OUT.parent/"phase143"
    paths=[src,hist,prev,PREV,last,OUT]
    all_ids=[(i,j) for folder,kind in [(src,"train_ids")]+[(p,"local_ids") for p in paths]
             for task in read(folder,kind) for i,j,*_ in task]
    assert len(set(all_ids))==len(all_ids)==384+448+370+254+89+34+220
    a,b,d,x,u,v2=[read(f,"inputs") for f in paths]
    assert a["specs"]==b["specs"]==d["specs"]==x["specs"]==u["specs"]
    seen={key(v) for group in a["groups"]+b["fresh"]+[d["fresh"],x["fresh"]] for task in group for v in task}
    new={key(v) for task in u["fresh"] for v in task}
    assert len(new)==34 and new.isdisjoint(seen)
    segments={key(v) for b2 in v2["cases"] for v in b2}
    assert len(segments)==220 and not segments.intersection(seen|new)
    learned={t[0]["spec"] for g in a["groups"] for t in g}
    info={}
    for k,tasks in (("second",v2["cases"]),("new",u["fresh"]),("fresh",x["fresh"]),("prior",d["fresh"][:8])):
        ids=[t[0]["spec"] for t in tasks]
        assert len(set(ids))==len(ids) and not learned.intersection(ids)
        info[k]=[".".join(a["specs"][i][n] for n in ("service","intent")) for i in ids]
    labels,scan={},{}
    for k,path,stream,widths,groups,offset in (
        ("new",last,"fresh",POOLS["new"],1,0),("fresh",PREV,"fresh",POOLS["fresh"],1,0),
        ("prior",prev,"fresh",POOLS["prior"]+POOLS["extra"],1,0),
        ("same",hist,"fresh",POOLS["same"],2,0),("old",src,"groups",POOLS["final"],2,24)):
        labels[k],scan[k]=answers(path,stream,widths,groups,offset)
    labels["second"],scan["second"],pairs=read_second(v2)
    changes=[]
    PUB.mkdir(exist_ok=True)
    for c,item in enumerate(items):
        truth={k:v[c if len(v)>1 else 0] for k,v in labels.items()}
        data=evaluate(item,c,truth)
        data["errors"],flips=paired_errors(item[0]["second"],truth["second"],pairs)
        changes.append(flips)
        np.savez_compressed(PUB/f"group{c}.npz",**data)
        for k in ("second","fresh","new","prior","final"):
            sizes=np.array(POOLS[k])[data["order"]] if k=="final" else POOLS[k]
            print(c,k,np.round((100*data[k].sum(-1)/np.asarray(sizes).reshape(-1,1,len(POOLS[k]))).mean((0,2)),4))
    audit=dict(names=info,scan=scan,trained=384,distinct_dialogues=len(all_ids),
               training_eval_overlap=0,learning_operation_overlap=0,blind_sealed_first=True,
               role_changes=changes,reference_mismatches=0,bank=read(OUT/"146","bank_info"),usage=[x[2] for x in items],
               verified=[{k:job(n)[k] for k in ("checks","clean","arms","has_probe")} for n in (147,148)])
    (PUB/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(NAMES,scan)


if __name__=="__main__":
    main()
