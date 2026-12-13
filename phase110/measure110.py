from plan110 import *
from measure101 import deliver,matrices,contrast
from material101 import stream,targets,by_domain
import numpy as np
import json


def analyze(path):
    y=targets()
    truth=np.asarray(y[N:])
    groups=by_domain(y[N:])
    info=json.loads((path/"complete.json").read_text())
    assert info["causality"]==51 and info["n"]==D+len(SEEDS)*30*16
    cold=np.asarray(info["cold"])
    assert cold.shape==(D,) and cold.min()>=0 and cold.max()<K
    rows=iter(json.loads(r) for r in (path/"decisions.jsonl").read_text().splitlines())
    check=np.zeros((3,2),dtype=np.int64)
    fractions=np.zeros((len(SEEDS),G,G,3,3))
    scores=np.zeros((len(SEEDS),G,G,3,7))
    def series():
        for rep,s in enumerate(SEEDS):
            v=np.load(path/f"series{rep}.npz",allow_pickle=False)
            local,joint,route,use=(v[k] for k in ("local","shared","route","use"))
            assert local.shape==joint.shape==(G,30,D) and route.shape==use.shape==(G,30,3,D)
            assert max(local.max(),joint.max())<K and use.dtype==np.bool_
            pred=np.empty((G,31,len(ARMS),D),dtype=np.uint8)
            pred[:,0]=cold
            seq=stream(s,y)
            for r in range(G):
                for h,d in enumerate(rotate(mix(s),r)):
                    ids=groups[d]
                    for j,b in enumerate(seq[(r+h)%G]):
                        t=3*h+j
                        seed,roll,step,picks,prior,sample=next(rows)
                        assert [seed,roll,step]==[s,r,t] and len(prior)==h+1
                        assert min(prior)>0 and abs(sum(prior)-1)<1.e-7
                        assert {b["ids"][i] for i in picks}==set(b["priority"][:len(b["ids"])//5])
                        q=route[r,t]
                        assert q.max()<=h
                        loc=np.minimum(3*q.astype(int)+2,t)
                        chosen=local[r,loc,np.arange(D)]
                        default=joint[r,t]
                        served=np.where(use[r,t],chosen,default[None])
                        pred[r,t+1]=np.concatenate([served,chosen,default[None]])
                        if not h:
                            assert np.array_equal(default,chosen[0])
                        fractions[rep,h,d,j]=use[r,t][:,ids].mean(-1)
                        scores[rep,h,d,j]=(pred[r,t+1][:,ids]==truth[ids]).mean(-1)
                        if r==0:
                            arm,pos,actual,saved=sample
                            assert arm==(t+rep)%3 and pos==((rep*30+t)*73+11)%(D//16)*16
                            assert saved==served[arm,pos:pos+16].tolist() and len(actual)==16
                            check[arm]+=[sum(a==b for a,b in zip(actual,saved,strict=True)),16]
                        else:
                            assert sample is None
            yield pred
    out=matrices(series(),[mix(s) for s in SEEDS],None,y,ARMS)
    assert next(rows,None) is None
    out["ratios"]=fractions.mean((0,2)).tolist()
    out["checks"]=check.tolist()
    out["verified"]=bool(check[:,0].sum()/check[:,1].sum()>=.99)
    pairs={}
    for j,o in enumerate(ORDERS):
        for key,i in (("always",j+3),("joint",6)):
            d=(scores[...,j]-scores[...,i]).mean(-1)
            pairs[o+"-"+key]={k:contrast(d[:,sl].mean(1)) for k,sl in
                         (("all",slice(None)),("short",slice(1,4)),("long",slice(7,None)))}
    ok=all(pairs[k]["all"]["interval"][1]>=-.01 for k in ("long-always","mixed-joint"))
    improve=all(pairs[k]["all"]["interval"][1]>0 for k in ("short-always","mixed-always"))
    out.update(cross=pairs,passed_guard=ok and improve)
    return out


if __name__=="__main__":
    deliver(HERE,analyze,ARMS[:1])
