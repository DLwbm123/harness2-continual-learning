"""Local only. Open evaluation states after validating all three prediction sets."""
from collections import Counter,defaultdict
import time
import json
import numpy as np
from seal import HERE,OUT,PREV,sealed
from select_rows import read,key
from arms import ARMS,FRESH,MATCHED

P=HERE/"recorded"


def answers(fresh):
    source,stream,widths,offset=(OUT,"fresh",FRESH,0) if fresh else (PREV,"groups",MATCHED,24)
    locs=json.loads((source/"local_ids.json").read_text())
    data=json.loads((source/"inputs.json").read_text())
    pending=defaultdict(list)
    ref=[[None]*n for n in widths*2]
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
            case=data[stream][c][t][d+offset]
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
    return [ref[:len(widths)],ref[len(widths):]],dict(counts)


def score(r,pos,old,fresh,matched,m,c):
    for idx,label,offset in ((pos,fresh,0),(old,matched,24)):
        expected=[[c,t,d+offset,i,j] for t,task in enumerate(label)
                  for d,y in enumerate(task) for i,j in np.ndindex(y.shape)]
        assert np.array_equal(idx,expected)
    def check(p,task,size):
        hits=np.zeros((*p.shape[:-1],size),dtype=bool)
        start=0
        for d,y in enumerate(task):
            x=p[...,start:start+y.size].reshape(p.shape[:-1]+y.shape)
            hits[...,d]=(np.maximum.accumulate(x,axis=-2)==y).all(axis=(-1,-2))
            start+=y.size
        assert start==p.shape[-1]
        return hits
    f=np.zeros((64,len(ARMS),len(FRESH),max(FRESH)),dtype=bool)
    start=0
    for t,task in enumerate(fresh):
        stop=start+sum(y.size for y in task)
        f[:,:,t]=check(r["fresh"][...,start:stop],task,max(FRESH))
        start=stop
    assert start==len(pos)
    main=np.zeros((64,2,len(ARMS),8,max(MATCHED)),dtype=bool)
    novel=np.zeros((64,3,max(MATCHED)),dtype=bool)
    for j,order in enumerate(r["order"]):
        b=r["bound"][j]
        preds=np.stack([r[k][j] for k in ("post","final")])
        for i,t in enumerate(order):
            main[j,:,:,i]=check(preds[...,b[i]:b[i+1]],matched[t],max(MATCHED))
        task=matched[order[5]]
        novel[j]=check(r["novel"][j,:,:sum(y.size for y in task)],task,max(MATCHED))
    data={k:r[k] for k in ("order","masks","stats","steps","norm")}
    data.update(fresh=f,post=main[:,0],final=main[:,1],novel=novel)
    with np.load(HERE.parent/"phase131"/"recorded"/f"{m}{c}.npz",allow_pickle=False) as ref:
        for k in ("post","final"):
            assert np.array_equal(data[k][:,[0,3]],ref[k][:,[0,6]])
    return data


def main():
    records=sealed(True)
    audits={}
    for n in (135,136):
        meta=json.loads((OUT/str(n)/"complete.json").read_text())
        assert meta["sealed"]<time.time()
        audits[n]={k:meta[k] for k in ("clean","modes","checks")}
    locs=[json.loads((path/(name+".json")).read_text())
          for path,name in ((PREV,"train_ids"),(PREV,"local_ids"),(OUT,"local_ids"))]
    assert len({(v[0],v[1]) for xs in locs for task in xs for v in task})==384+448+370
    a,b=[json.loads((path/"inputs.json").read_text()) for path in (PREV,OUT)]
    train={key(v) for group in a["groups"] for task in group for v in task}
    fresh_keys={key(v) for group in b["fresh"] for task in group for v in task}
    assert len(fresh_keys)==370 and train.isdisjoint(fresh_keys)
    fresh,au=answers(True)
    matched,av=answers(False)
    assert (au["dialogues"],av["dialogues"])==(370,448)
    P.mkdir(exist_ok=True)
    for (mode,c),(r,pos,old) in records.items():
        out=score(r,pos,old,fresh[c],matched[c],mode,c)
        np.savez_compressed(P/f"{mode}{c}.npz",**out)
    result=dict(fresh=au,matched=av,validation=audits,training_cases=384,
                evaluation_after_all_sealed=True,N_sealed_before_supervised_run=True,
                train_test_id_overlap=0,previous_pool_fresh_text_overlap=0,
                previous_base_and_soft_prediction_mismatches=0)
    print(au,av)
    (P/"audit.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
