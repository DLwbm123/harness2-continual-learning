from plan106 import *
from material106 import orders
from material101 import targets,stream,by_domain,DOMAIN
from measure101 import deliver,matrices,trends,contrast
import json
import numpy as np

def margins(v):
    # v has axes repetition, history, domain, budget
    z=v[...,1:].mean(-1)-v[...,0]
    return np.einsum("rhd,h->rd",z[:,1:],np.arange(-4,5)/60.)

def analyze(path):
    y=targets()
    groups=by_domain(y[N:])
    truth=np.array(y[N:])
    dom=np.array(DOMAIN)[truth]
    log=iter(json.loads(r) for r in (path/"decisions.jsonl").read_text().splitlines())
    raw=json.loads((path/"complete.json").read_text())
    assert raw["prefix_error"]<1.e-10
    count=len(SEEDS)
    choice=np.zeros((count,G,G,3,len(ROUTES)))
    curves=np.zeros((count,G,G,4,4))
    bypos=np.zeros((3,4,4),dtype=np.int64)
    def series():
        for rep,seed in enumerate(SEEDS):
            src=np.load(path/f"series{rep}.npz",allow_pickle=False)
            v,route,local=(src[k] for k in ("pred","which","active"))
            assert (route[:,0]==255).all() and route.shape==(G,31,5,D)
            assert local.shape==(G,30,D)
            order=orders(seed,y)
            for j in range(3):
                slots=np.asarray(order[j])
                labels=dom[slots]
                first=np.r_[True,labels[1:]!=labels[:-1]]
                lag=np.arange(D)-np.maximum.accumulate(np.where(first,np.arange(D),0))
                bins=np.digitize(lag,[1,4,16])
                order[j]=[slots[bins==g] for g in range(4)]
            seq=stream(seed,y)
            for r in range(G):
                domains=rotate(mix(seed),r)
                for h,d in enumerate(domains):
                    ids=groups[d]
                    match=v[r,3*h:3*h+4,:3][:,:,ids]==truth[ids]
                    curves[rep,h,d,:3]=match.mean(2).T
                    curves[rep,h,d,3,0]=(v[r,0,0,ids]==truth[ids]).mean()
                    for j,b in enumerate(seq[(h+r)%G]):
                        t=h*3+j+1
                        s,a,q,p,temp=next(log)
                        assert (s,a,q)==(seed,r,t) and 0<=temp<=4096.
                        assert {b["ids"][u] for u in p}==set(b["priority"][:len(b["ids"])//5])
                        z=route[r,t]
                        assert z.max()<=h
                        # Reconstruct the learned arm from saved local predictions.
                        pos=np.minimum((z.astype(int)+1)*3,t)-1
                        raw=local[r,pos,np.arange(D)]
                        assert np.array_equal(raw,v[r,t,[0,4,5,6,7]])
                        choice[rep,h,d,j]=(z[:,ids]==h).mean(1)
                        curves[rep,h,d,3,j+1]=(local[r,t-1,ids]==truth[ids]).mean()
                for j,(a,b) in enumerate([(0,0),(3,6),(4,7)]):
                    routing=np.asarray(domains)[route[r,-1,a]]
                    for k,ix in enumerate(order[j]):
                        bypos[j,k]+=np.array([len(ix),sum(routing[ix]==dom[ix]),
                            sum(v[r,-1,b,ix]==truth[ix]),sum(v[r,-1,5,ix]==truth[ix])])
            yield v
    report=matrices(series(),[mix(s) for s in SEEDS],None,y,ARMS)
    assert next(log,None) is None
    report["assigned"]={k:choice[...,i].mean((0,2)).tolist() for i,k in enumerate(ROUTES)}
    report["switches"]=bypos.tolist()
    report["recipient"]=trends(curves[:,:,:,3])
    report["slope_difference"]={a:contrast(margins(curves[:,:,:,0])-margins(curves[:,:,:,j]))
                     for j,a in enumerate(ARMS[1:3],1)}
    primary=report["arms"]["auto"]
    report["passed"]=primary["passed_speed"] and primary["passed_retention"] and all(
             report["pairs"]["auto-"+a]["learn"]["interval"][1]>0 for a in ARMS[1:4])
    return report


if __name__=="__main__":
    deliver(HERE,analyze,ARMS[:1])
