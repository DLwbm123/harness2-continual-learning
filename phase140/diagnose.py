"""Post-hoc diagnostics only. Run locally after scoring. Emit grouped counts, no texts or IDs."""
from collections import Counter
import json
import sys
import numpy as np
from audit import HERE,PUBLIC,OUT,get,finished
from settings import FRESH,OLD,DRAWS
from score import answers,read,key
from prepare import read as source


def selection():
    truth=get(OUT.parent/"phase131"/"events.npz")
    r,y=truth["rows"],truth["events"]
    results=[]
    for c in (0,1):
        data=get(PUBLIC/f"group{c}.npz")
        bl=get(OUT/"141"/f"out{c}.npz",["log","mask"])
        gt=get(OUT/"142"/f"out{c}.npz",["chosen"])["chosen"]
        d=data["probe"][:,:,1]-data["probe"][:,:,0]
        active=gt[:,:,0].any(-1)
        zz=(data["near"][:,:,1].astype(float)-data["near"][:,:,0]).sum(-1)
        ids=np.stack([data["order"][:,1+s:4+s] for s in range(4)],1)
        zz=100*zz/np.array(OLD)[ids]
        z=dict(positive_tasks=np.bincount((d[active]>0).sum(-1),minlength=4).tolist(),
               negative_tasks=np.bincount((d[active]<0).sum(-1),minlength=4).tolist(),
               gt_on_improved_probe_ops=float(zz[d>0].mean()),
               gt_on_unchanged_probe_ops=float(zz[(d==0)&active[...,None]].mean()))
        allow=bl["log"][...,6]==1
        rp=allow&bl["mask"]
        z["common_with_rp"]=int((rp & gt[:,:,0]).sum())
        for arm,index in [("eligible",allow),("rp",rp),("gt",gt[:,:,0])]+[(f"draw{i}",gt[:,:,i+1]) for i in range(DRAWS)]:
            valid,dispute,neg,distinct=[],[],[],set()
            for j,s,i in np.argwhere(index):
                t=data["order"][j,s]
                arch=np.flatnonzero((r[:,0]==c)&(r[:,1]==t)&(r[:,2]>=8)&(r[:,2]<16))
                k,label,conflict=bl["log"][j,s,i,:3]
                row=arch[k]
                assert r[row,2]==8+i
                same=arch[(r[arch,2]==8+i)&(r[arch,4]==r[row,4])]
                assert y[same].sum()==1
                hit=same[y[same]][0]
                valid.append(int(r[row,3]<=r[hit,3] and y[row]==label))
                dispute.append(int(conflict))
                neg.append(int(label==0))
                distinct.add(int(row))
            z[arm]=dict(writes=len(valid),distinct_positions=len(distinct),valid=sum(valid),
                        conflicts=sum(dispute),negative_targets=sum(neg))
        results.append(z)
    return results


def held_out():
    dataset=read(OUT,"inputs")
    pool=dataset["fresh"]
    loc=read(OUT,"local_ids")
    old=read(OUT.parent/"phase131","inputs")
    train=[v for g in old["groups"] for b in g for v in b[:24]]
    first={key(v)[0] for v in train}
    stems={(tuple(f),tuple(a)) for v in train for f in old["specs"][v["spec"]]["fields"] for a in v["turns"]}
    truth=answers(OUT,"fresh",FRESH,1,0)[0][0]
    mismatch=Counter()
    missing_in_call=0
    overlap,initial=0,0
    for t,task in enumerate(pool):
        for h,v in enumerate(task):
            info=dataset["specs"][v["spec"]]
            initial+=int(key(v)[0] in first)
            overlap+=sum((tuple(f),tuple(a)) in stems for f in info["fields"] for a in v["turns"])
            flag=truth[t][h]
            if flag[-1].all():
                continue
            i,j,_,n=loc[t][h]
            turn=source(f"dialogues_{i:03d}")[j]["turns"][2*n-1]
            call=[f["service_call"] for f in turn["frames"] if f.get("service_call")][0]
            for k in np.flatnonzero(~flag[-1]):
                name=info["fields"][k][0]
                mismatch[f"{info['service']}.{info['intent']}.{name}"]+=1
                missing_in_call+=int(name not in call["parameters"])
    return dict(terminal=dict(mismatch),also_missing_in_call=missing_in_call,initial_overlap=initial,
                identical_field_turn_prompts=overlap)


if __name__=="__main__":
    finished(142)
    assert (PUBLIC/"audit.json").exists()
    data=dict(selected=selection(),fresh=held_out())
    print(data)
    (PUBLIC/"diagnostics.json").write_text(json.dumps(data,indent=2)+"\n")
