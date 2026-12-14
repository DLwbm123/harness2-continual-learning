"""Generate a separate synthetic bank, then encode unseen evaluation segments."""
import json
import numpy as np
from support import evidence,HERE,stage,definition
from grammar import extract
from pairs import compatible,render


def build(tasks,train):
    rows,given,asked=evidence()
    prompts={}
    labels={}
    table=[]
    counts=[]
    for c,group in enumerate(tasks):
        schemas=[train[str(k)] for k in group]
        with np.load(stage(141)/f"out{c}.npz",allow_pickle=False) as f:
            order,log=f["order"],f["log"]
        source={}
        for j,s,i in zip(*np.where(log[...,6]==1)):
            t=int(order[j,s])
            k,y=map(int,log[j,s,i,:2])
            assert source.setdefault((t,k),y)==y
        seen=0
        for (t,k),y in sorted(source.items()):
            idx=np.flatnonzero((rows[:,0]==c)&(rows[:,1]==t))
            row=rows[idx[k]]
            assert row[5]==group[t]
            ii=idx[(rows[idx,2]==row[2])&(rows[idx,3]==row[3])]
            assert (rows[ii,4]==np.arange(len(ii))).all()
            rule=extract(schemas[t],row[4],y,row[3]>0,asked[ii],given[ii])
            if not compatible(schemas[t],rule):
                continue
            seed=c*103+t*23+k
            seen+=1
            for u,h,g,f,prev,no,yes,direct,geo,side in render(rule,seed):
                pair=[]
                for truth,reply in enumerate((no,yes)):
                    q=definition({},f,prev,reply)
                    assert labels.setdefault(q,truth)==truth
                    pair.append(prompts.setdefault(q,len(prompts)))
                table.append([c,t,k,u,h,g,*pair,direct,geo,side,y])
        counts.append([len(source),seen])
    info=dict(distinct=len(prompts),pair_count=len(table),sources_and_eligible=counts)
    print("training",info,flush=True)
    (HERE/"bank_info.json").write_text(json.dumps(info)+"\n")
    np.savez_compressed(HERE/"bank.npz",rows=np.array(table,np.int32),targets=np.array([labels[t] for t in prompts],bool))
    return list(prompts)


def read():
    data=json.loads((HERE/"inputs.json").read_text())
    assert set(data)=={"tasks","train","exam","cases"} and set(data["train"]).isdisjoint(data["exam"])
    prompts=build(data["tasks"],data["train"])
    ban=set(prompts)
    keys=[[-2,0,i,0,0,0] for i in range(len(prompts))]
    for t,task in enumerate(data["cases"]):
        for d,v in enumerate(task):
            assert set(v)=={"turns","spec"}
            b=data["exam"][str(v["spec"])]
            for u,(a,r) in enumerate(v["turns"]):
                for j,field in enumerate(b["fields"]):
                    text=definition(b,field,a,r)
                    assert text not in ban
                    prompts.append(text)
                    keys.append([-1,t,d,u,j,v["spec"]])
    return [prompts],keys
