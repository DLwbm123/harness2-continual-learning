"""Compile synthetic training pairs independently of evaluation inputs."""
import json
from collections import Counter
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def stage(n):
    return ROOT/(("phase" if (ROOT/"phase89").exists() else "trial")+str(n))

sys.path.insert(0,str(stage(89)))
from design89 import definition
from grammar import pair,extract


def evidence():
    # No GT files. Restrict signals to the archive portion of the training data.
    folder=stage(131)
    with np.load(folder/"index.npz",allow_pickle=False) as z:
        rows=z["rows"]
    pieces=[[],[],[],[]]
    for m in json.loads((folder/"complete.json").read_text())["parts"]:
        k=m["k"]
        with np.load(folder/f"part{k}_{m['i']:05d}.npz",allow_pickle=False) as z:
            pieces[k].append(z["margin"])
    short,long,ask,review=[np.concatenate(v) for v in pieces]
    use=(rows[:,2]>=8)&(rows[:,2]<16)
    rr=rows[use]
    seen=np.stack([v[use]>=0 for v in (short,long,review)]).sum(0)>=2
    asked=np.zeros(len(rr),bool)
    ix=rr[:,6]>=0
    asked[ix]=ask[rr[ix,6]]>=0
    assert len(seen)==1195
    return rr,seen,asked


def compile_bank(tasks,train):
    rows,given,asked=evidence()
    questions={}
    records=[]
    counts=Counter()
    labels={}
    for c,group in enumerate(tasks):
        schemas=[train[str(n)] for n in group]
        with np.load(stage(141)/f"out{c}.npz",allow_pickle=False) as z:
            order,log=z["order"],z["log"]
        seeds={}
        for j,s,i in zip(*np.where(log[...,6]==1)):
            t=int(order[j,s])
            k,y=map(int,log[j,s,i,:2])
            assert seeds.setdefault((t,k),y)==y
        for (t,k),y in sorted(seeds.items()):
            idx=np.flatnonzero((rows[:,0]==c)&(rows[:,1]==t))
            row=rows[idx[k]]
            assert row[5]==group[t]
            ii=idx[(rows[idx,2]==row[2])&(rows[idx,3]==row[3])]
            assert (rows[ii,4]==np.arange(len(ii))).all()
            rule=extract(schemas[t],row[4],y,row[3]>0,asked[ii],given[ii])
            counts["sources"]+=1
            counts["positive"]+=y
            counts["with_other"]+=int(bool(rule.given))
            counts["reply"]+=int(rule.follow)
            for u,b in enumerate(schemas):
                for generic in range(1 if u==t else 2):
                    for style in (0,1):
                        seed=113*c+37*t+11*k+u
                        examples,meta=pair(rule,b,seed,style,bool(generic))
                        indices=[]
                        for target,(field,prev,now) in enumerate(examples):
                            text=definition(b,b["fields"][field],prev,now)
                            assert labels.setdefault(text,target)==target
                            indices.append(questions.setdefault(text,len(questions)))
                        assert indices[0]!=indices[1]
                        records.append([c,t,k,u,generic,style,*indices,int(meta["swap"]),
                                        meta["others"],int(meta["follow"]),int(meta["match"]),
                                        int(rule.supplied),int(meta["same_role"])])
    # Preserve row references privately. A text generated twice is encoded only once.
    np.savez_compressed(HERE/"bank.npz",rows=np.array(records,dtype=np.int32),
                        targets=np.array([labels[q] for q in questions],bool))
    counts.update(rendered_pairs=len(records),distinct_prompts=len(questions))
    (HERE/"bank_info.json").write_text(json.dumps(dict(counts))+"\n")
    print("programs",dict(counts),flush=True)
    return list(questions)


def read():
    data=json.loads((HERE/"inputs.json").read_text())
    assert set(data)=={"train","tasks","exam","fresh"} and set(data["train"]).isdisjoint(data["exam"])
    prompts=compile_bank(data["tasks"],data["train"])
    keys=[[-2,0,i,0,0,0] for i in range(len(prompts))]
    for t,task in enumerate(data["fresh"]):
        for d,v in enumerate(task):
            assert set(v)=={"turns","spec"}
            b=data["exam"][str(v["spec"])]
            for u,(a,r) in enumerate(v["turns"]):
                for j,field in enumerate(b["fields"]):
                    text=definition(b,field,a,r)
                    prompts.append(text)
                    keys.append([-1,t,d,u,j,v["spec"]])
    return [prompts],keys
