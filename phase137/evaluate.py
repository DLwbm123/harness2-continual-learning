"""After all prediction files are closed, score raw states and release dialogue flags only."""
from collections import Counter,defaultdict
import json
import time
import numpy as np
from seal import HERE,P,OUT,PREV,sealed
from select_rows import key,read
from rules import NAMES,TRANSFER,NEW,SAME,OLD

SOURCE=OUT.parent/"phase131"


def answers(path,stream,widths,groups,offset):
    locs=json.loads((path/"local_ids.json").read_text())
    data=json.loads((path/"inputs.json").read_text())
    pending=defaultdict(list)
    ref=[[None]*n for n in widths*groups]
    counts=Counter()
    assert len(locs)==len(ref)
    for task,rows in enumerate(locs):
        assert len(rows)==len(ref[task])
        for d,(i,j,spec,n) in enumerate(rows):
            pending[i].append((task,d,j,spec,n))
    for i,entries in pending.items():
        docs=read(f"dialogues_{i:03d}")
        for task,d,j,spec,n in entries:
            c,t=divmod(task,len(widths))
            info=data["specs"][spec]
            group=data[stream] if groups==1 else data[stream][c]
            case=group[t][d+offset]
            assert case["spec"]==spec and len(case["turns"])==n
            actual=[]
            for u,turn in enumerate(docs[j]["turns"][:2*n:2]):
                assert turn["utterance"][:700]==case["turns"][u][1]
                frames=[f for f in turn["frames"] if f["service"]==info["service"]]
                assert len(frames)<=1
                values=frames[0]["state"]["slot_values"] if frames else {}
                actual.append([bool(values.get(k)) for k,_ in info["fields"]])
                counts["absent_frames"]+=int(not frames)
            y=np.asarray(actual,dtype=bool)
            assert y.shape==(n,len(info["fields"]))
            counts["dialogues"]+=1
            counts["terminal_mismatch"]+=int(not y[-1].all())
            counts["not_monotone"]+=int((y[:-1]&~y[1:]).any())
            counts["fields_by_turn"]+=y.size
            ref[task][d]=y
    return [ref[i*len(widths):(i+1)*len(widths)] for i in range(groups)],dict(counts)


def check(p,task,pad):
    hits=np.zeros((*p.shape[:-1],pad),dtype=bool)
    start=0
    for d,y in enumerate(task):
        x=p[...,start:start+y.size].reshape(p.shape[:-1]+y.shape)
        hits[...,d]=(np.maximum.accumulate(x,axis=-2)==y).all(axis=(-1,-2))
        start+=y.size
    assert start==p.shape[-1]
    return hits


def natural(raw,truth,widths):
    y=np.zeros((64,len(NAMES),len(widths),max(widths)),dtype=bool)
    start=0
    for t,task in enumerate(truth):
        stop=start+sum(x.size for x in task)
        y[:,:,t]=check(raw[...,start:stop],task,max(widths))
        start=stop
    assert start==raw.shape[-1]
    return y


def score(item,fresh,same,old,m,c):
    r,pos,ps,po=item
    for idx,label,group,offset in ((pos,fresh,-1,0),(ps,same,c,0),(po,old,c,24)):
        expected=[[group,t,d+offset,i,j] for t,task in enumerate(label)
                  for d,y in enumerate(task) for i,j in np.ndindex(y.shape)]
        assert np.array_equal(idx,expected)
    previous=np.zeros((64,2,len(NAMES),8,max(OLD)),dtype=bool)
    for j,order in enumerate(r["order"]):
        b=r["bound"][j]
        pred=np.stack([r[k][j] for k in ("post","final")])
        for i,t in enumerate(order):
            previous[j,:,:,i]=check(pred[...,b[i]:b[i+1]],old[t],max(OLD))
    hits=natural(r["fresh"],fresh,NEW)
    data={k:r[k] for k in ("order","counts","norm")}
    data.update(fresh=hits[:,:,:8,:max(TRANSFER)],extra=hits[:,:,8:],same=natural(r["same"],same,SAME),
                post=previous[:,0],final=previous[:,1])
    prior="N" if m=="O" else m
    with np.load(HERE.parent/"phase134"/"recorded"/f"{prior}{c}.npz",allow_pickle=False) as z:
        for k,v in (("same","fresh"),("post","post"),("final","final")):
            assert np.array_equal(data[k][:,:2],z[v][:,:2])
    return data


def main():
    records=sealed(True)
    audits={}
    for n in (138,139):
        meta=json.loads((OUT/str(n)/"complete.json").read_text())
        assert meta["sealed"]<time.time()
        audits[n]={k:meta[k] for k in ("clean","modes","checks")}
    locs=[json.loads((path/(name+".json")).read_text()) for path,name in
          ((SOURCE,"train_ids"),(SOURCE,"local_ids"),(PREV,"local_ids"),(OUT,"local_ids"))]
    assert len({(v[0],v[1]) for pool in locs for task in pool for v in task})==384+448+370+254
    source,last,new=[json.loads((folder/"inputs.json").read_text()) for folder in (SOURCE,PREV,OUT)]
    seen={key(v) for group in source["groups"]+last["fresh"] for task in group for v in task}
    now={key(v) for task in new["fresh"] for v in task}
    assert len(now)==254 and now.isdisjoint(seen)
    assert new["archives"]==last["archives"] and new["specs"]==source["specs"]==last["specs"]
    fresh,a=answers(OUT,"fresh",NEW,1,0)
    same,b=answers(PREV,"fresh",SAME,2,0)
    old,d=answers(SOURCE,"groups",OLD,2,24)
    P.mkdir(exist_ok=True)
    for (m,c),item in records.items():
        out=score(item,fresh[0],same[c],old[c],m,c)
        np.savez_compressed(P/f"{m}{c}.npz",**out)
    result=dict(new=a,previous=b,matched=d,validation=audits,training_cases=384,
                evaluation_after_all_sealed=True,N_sealed_before_supervised_run=True,
                train_test_id_overlap=0,previous_pool_fresh_text_overlap=0,
                previous_base_and_all_prediction_mismatches=0)
    print(a,b,d)
    (P/"audit.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
