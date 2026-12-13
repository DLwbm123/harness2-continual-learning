"""Offline-only outcome builder. Run locally after all decisions are sealed."""
from collections import defaultdict,Counter
from pathlib import Path
import sys
import gzip
import json
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT/"runs"/"phase114"
PROC=OUT/"115"
RECORD=HERE/"recorded"
ARMS=("Base","H","M","Both","Fixed","Independent","Local","Value","Shift")


def dialog_answers():
    import prepare
    locs=json.loads((OUT/"local_ids.json").read_text())
    specs=json.loads((OUT/"inputs.json").read_text())["specs"]
    key=defaultdict(list)
    reference=[[] for _ in locs]
    for j,service in enumerate(locs):
        assert len(service)==48
        for k,(file_i,record,op,t) in enumerate(service):
            key[file_i].append((j,k,record,op,t))
            reference[j].append(None)
    audit=Counter()
    for i,part in sorted(key.items()):
        dataset=prepare.read(f"dialogues_{i:03d}")
        for j,k,r,op,t in part:
            turns=dataset[r]["turns"]
            b=specs[op]
            ref=[]
            for z in range(t):
                frames=[a for a in turns[2*z]["frames"] if a["service"]==b["service"]]
                assert len(frames)<=1
                audit["turns"]+=1
                audit["missing_service"]+=int(not frames)
                values=frames[0]["state"]["slot_values"] if frames else {}
                ref.append([bool(values.get(name)) for name,_ in b["fields"]])
            ref=np.array(ref,dtype=bool)
            audit["dialogs"]+=1
            audit["incomplete_last"]+=int(not ref[-1].all())
            audit["nonmonotone"]+=int((ref[:-1]&~ref[1:]).any())
            reference[j][k]=ref
    return reference,dict(audit)


def exam_answers():
    import pyarrow.parquet as pq
    loc=json.loads((OUT/"exam_ids.json").read_text())
    a=ROOT/"runs"/"phase112"
    # No learning or probe items in the scoring subset.
    ids=[np.r_[192+1408*i+1024:192+1408*(i+1),i*48:i*48+48] for i in range(4)]
    data={}
    for part in ("train","validation"):
        table=pq.read_table(a/(part+".parquet"),columns=["cop"])
        assert json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["cop"]["names"]==list("abcd")
        data[part]=table["cop"]
    ref=np.array([[data[loc[t][0]][loc[t][1]].as_py() for t in ii] for ii in ids])
    assert ref.shape==(4,432) and ref.min()==0 and ref.max()==3
    return ref


def check_log(seq):
    order=seq["order"]
    steps=seq["paths"]
    assert tuple(steps)==ARMS
    assert sorted(order)==list(range(len(order)))
    g=np.eye(7)
    b=np.zeros(7)
    prev=None
    for t,r in enumerate(steps["Value"]):
        assert r["task"]==order[t] and r["start"]==(steps["Value"][t-1]["mask"] if t else 0)
        assert not (r["start"]&(1<<order[t]))
        x=np.array(r["features"])
        pr=np.array(r["proxy"])
        assert np.all((pr>=0)&(pr<=1))
        if t:
            g+=np.outer(prev,prev)
            b+=prev*r["settled"]
        else:
            assert r["settled"] is None
        v=x@np.linalg.solve(g,b)
        assert abs(v-r["forecast"])<1.e-10
        assert r["action"]==int((pr+[0,0,v,v]).argmax())
        prev=x
    for name in ("Local","Independent"):
        for r in steps[name]:
            assert r["action"]==int(np.argmax(r["proxy"]))
    assert sorted(r["action"] for r in steps["Shift"])==sorted(r["action"] for r in steps["Value"])


def score(prefix,num,ref,positions=None):
    medical=prefix!="dialog"
    f=PROC/f"{prefix}_{num}"
    with gzip.open(str(f)+".json.gz","rt") as fp:
        logs=json.load(fp)
    n=len(logs[0]["order"])
    for log in logs:check_log(log)
    orders=np.array([row["order"] for row in logs])
    nf=len(orders)
    raw=np.load(str(f)+".npz",allow_pickle=False)
    flat=np.concatenate((raw["main"].reshape(nf,27,-1),raw["branch"],raw["prior"]),axis=1)
    assert flat.shape[1]==33
    k=(ref.shape[1] if medical else 48)
    hits=np.zeros((nf,33,n,k),dtype=bool)
    picks=np.zeros((nf,n,9),dtype=np.uint8)
    proxy=np.zeros((nf,n,4))
    forecast=np.zeros((nf,n))
    settled=np.full((nf,n),np.nan)
    for a,seq in enumerate(logs):
        offset=0
        for t,j in enumerate(seq["order"]):
            r=seq["paths"]["Value"][t]
            for u,name in enumerate(ARMS):
                picks[a,j,u]=seq["paths"][name][t]["action"]
            proxy[a,j]=r["proxy"]
            forecast[a,j]=r["forecast"]
            if t:
                settled[a,j]=r["settled"]
            start=offset
            if medical:
                hits[a,:,j]=flat[a,:,offset:offset+k]==ref[j]
                offset+=k
            else:
                task=12*num+j
                for q,y in enumerate(ref[task]):
                    rows,width=y.shape
                    observed=flat[a,:,offset:offset+y.size].reshape(33,rows,width)
                    assert observed.max()<=1
                    obs=np.maximum.accumulate(observed,axis=1)
                    hits[a,:,j,q]=(obs==y).all((1,2))
                    offset+=y.size
                if not a:
                    recorded=positions[(positions[:,0]==num)&(positions[:,1]==j),2:]
                    expected=[[i+48,b,c] for i,y in enumerate(ref[task])
                              for b in range(len(y)) for c in range(y.shape[1])]
                    assert np.array_equal(recorded,expected)
            # Confirm the selected branch, unchanged outputs and the last-task endpoint.
            rawslice=flat[a,:,start:offset]
            assert np.array_equal(rawslice[22],rawslice[27+r["action"]])
            assert np.array_equal(rawslice[21],rawslice[27])
            assert np.array_equal(rawslice[16],rawslice[17])
            if t==n-1:
                assert np.array_equal(rawslice[1:27:3],rawslice[2:27:3])
        assert offset==flat.shape[-1]
    data=dict(order=orders,main=hits[:,:27].reshape(nf,9,3,n,k),
              branch=hits[:,27:31],prior=hits[:,31:],action=picks,proxy=proxy,
              forecast=forecast,settled=settled)
    print(prefix,num,k,"final",np.round(data["main"][:,:,2].mean((0,2,3))*100,2),flush=True)
    return data


def main():
    assert (PROC/"exit1").read_text().strip()=="0"
    info=json.loads((PROC/"complete.json").read_text())
    assert tuple(info["arms"])==ARMS and len(info["parts"])==18
    assert sum(s["flows"] for s in info["parts"])==286
    pos=np.load(PROC/"position.npz",allow_pickle=False)["rows"]
    dialog,audit=dialog_answers()
    print(audit)
    for r in range(2):
        data=score("dialog",r,dialog,pos)
        np.savez_compressed(RECORD/f"dialog{r}.npz",**data)
    exam=exam_answers()
    for prefix in ("core","four"):
        batches=[score(prefix,r,exam) for r in range(8)]
        d={name:np.concatenate([b[name] for b in batches]) for name in batches[0]}
        np.savez_compressed(RECORD/f"{prefix}.npz",**d)
    (RECORD/"observation.json").write_text(json.dumps(audit,indent=2)+"\n")


def rotation():
    global PROC
    import pyarrow.parquet as pq
    initial=PROC
    PROC=OUT/"119"
    assert (PROC/"exit1").read_text().strip()=="0"
    info=json.loads((PROC/"complete.json").read_text())
    assert len(info["parts"])==32
    locs=json.loads((OUT/"repeat_ids.json").read_text())
    assert len(locs)==2048 and all(p=="train" for p,i in locs)
    col=pq.read_table(ROOT/"runs"/"phase112"/"train.parquet",columns=["cop"])["cop"]
    y=np.array([col[i].as_py() for p,i in locs]).reshape(4,512)
    for name in ("single3","balanced3","single4","balanced4"):
        batches=[score(name,r,y) for r in range(8)]
        d={k:np.concatenate([b[k] for b in batches]) for k in batches[0]}
        if name.startswith("single"):
            orig="core" if name.endswith("3") else "four"
            with np.load(RECORD/(orig+".npz"),allow_pickle=False) as previous:
                for k in ("order","action","proxy","forecast","settled"):
                    assert np.array_equal(d[k],previous[k],equal_nan=True),k
        np.savez_compressed(RECORD/(name+".npz"),**d)
    PROC=initial


if __name__=="__main__":
    if sys.argv[1:]==["rotation"]:
        rotation()
    else:
        main()
