"""Separate the already-seen rotation diagnostic from the new order study."""
from plan111 import *
from material108 import sequence,targets
from material102 import samples
from material101 import by_domain
from measure101 import contrast,retention,deliver
from measure108 import dense
from functools import lru_cache
import numpy as np
import json


@lru_cache(None)
def positions(n):
    rng=np.random.default_rng(1110)
    return rng.integers(0,n,(4000,n)),rng.integers(0,G,(4000,G))


def sensitivity(v):
    out=contrast(v)
    r,d=positions(len(v))
    avg=v[r[:,:,None],d[:,None,:]].mean((1,2))
    out["crossed"]=[v.mean(),*np.sort(avg)[[99,3899]].tolist()]
    return out


def diagnostics(z):
    values={"L":z[..., [1,4,16]].mean(-1)-z[...,0],
            "dense":z[...,1:].mean(-1)-z[...,0],
            "early":z[...,1:5].mean(-1)}
    for tau in (50,70):
        stable=np.logical_and.accumulate((z>=tau/100)[...,::-1],axis=3)[...,::-1]
        values["rate"+str(tau)]=stable.any(-1).astype(float)
        values["time"+str(tau)]=np.where(stable.any(-1),STEP*stable.argmax(-1),128)
    out={}
    for key,v in values.items():
        out[key]={
           "long_short":sensitivity(v[:,7:].mean(1)-v[:,1:4].mean(1)),
           "slope":sensitivity(np.einsum("rhd,h->rd",v[:,1:],np.arange(-4,5)/60.)),
           "early_slope":sensitivity((v[:,3]-v[:,1])*.5),
           "late_slope":sensitivity(np.einsum("rhd,h->rd",v[:,3:],np.arange(-3,4)/28.)),
           "long_middle":sensitivity(v[:,7:].mean(1)-v[:,4:7].mean(1)),
           "nine_three":sensitivity(v[:,9]-v[:,3])}
    m=values["time50"]
    paired=m[:,7:]-m[:,1:4]
    out["earlier_equal_later"]=[int(np.sum(q)) for q in (paired<0,paired==0,paired>0)]
    out["adjacent_diff"]=np.diff(m.mean((0,2))).tolist()
    return out


def evaluate(v,old,flips):
    a=dense(v[:,:,:,0])
    a.update(retention(old,flips.sum(0)))
    review=diagnostics(v[:,:,:,0])
    final=np.stack([old[:,j,:,G-1-j] for j in range(G-1)],axis=1)
    review["retention"]=sensitivity((final-old[:,:-1,:,0]).mean(1))
    criteria={}
    for style in ("interval","by_repeat","crossed"):
        faster=all(review["time50"][q][style][2]<0 for q in ("long_short","slope"))
        maintained=review["rate50"]["long_short"][style][1]>=-.01
        later=all(review["time50"][q][style][2]<0 for q in ("late_slope","long_middle"))
        criteria[style]=dict(time50=bool(faster and maintained),later=bool(later),
            keep=bool(review["retention"][style][1]>=-.01))
    return dict(arms={"last16":a,"local":dense(v[:,:,:,1])},checks=review,criteria=criteria)


def analyze(path):
    y=targets()
    truth=np.asarray(y[N:])
    groups=by_domain(y[N:])
    notes=json.loads((path/"complete.json").read_text())
    cold=np.asarray(notes["cold"])
    assert cold.shape==(D,) and notes["prefill"]["n"]==D and all(p["n"]==G*16 for p in notes["parts"])
    logs=iter(json.loads(x) for x in (path/"decisions.jsonl").read_text().splitlines())
    key=stage(107)/"recorded/decisions.jsonl"
    originals=iter(json.loads(x) for x in key.read_text().splitlines())
    n=len(SEEDS)
    v=np.full((n,G,G,2,B+1),np.nan)
    track=np.full((n,G,G,G),np.nan)
    flips=np.zeros((n,G,2),dtype=np.int64)
    matched=np.empty((len(OLD),G,G,B+1))
    agrees=np.zeros((2,B,2),dtype=np.int64)
    same=np.zeros((4,2),dtype=np.int64)
    for rep,s in enumerate(SEEDS):
        group=int(rep>=len(OLD))
        if group==0:
            ids107=samples(y,rep)
        seq=sequence(s,y)
        archive=np.load(path/f"series{rep}.npz",allow_pickle=False)
        local=archive["local"]
        routes=archive["route"]
        assert local.shape==routes.shape==(G,G,B,D) and local.max()<K
        for r in range(G):
            if group==0:
                seed,roll,old=next(originals)
                assert (seed,roll)==(s,r)
            saved=[]
            initial=cold
            history=rotate(mix(s),r)
            for h,d in enumerate(history):
                g=groups[d]
                x=routes[r,h]
                assert x.max()<=h
                # Assemble the deployed prediction for every budget from the frozen local heads.
                z=local[r,h]
                earlier=local[r,:h+1,-1]
                served=np.where(x==h,z,earlier[x,np.arange(D)])
                full=np.concatenate((initial[None],served),axis=0)
                v[rep,h,d,0]=(full[:,g]==truth[g]).mean(1)
                v[rep,h,d,1,0]=(cold[g]==truth[g]).mean()
                v[rep,h,d,1,1:]=(z[:,g]==truth[g]).mean(1)
                if not r:
                    a,b,c,t,(p,native,read)=next(logs)
                    assert (a,b,c)==(s,r,h) and inspect_at(rep,h,t)
                    assert p==((rep*G+h)*73+11)%(D//16)*16 and len(native)==16
                    assert read==served[t,p:p+16].tolist()
                    agrees[group,t]+=[sum(u==w for u,w in zip(native,read,strict=True)),16]
                a,b,c,e,queries=next(logs)
                assert (a,b,c,e)==(s,r,h,-1)
                for block,pick in zip(seq[(r+h)%G],queries,strict=True):
                    assert pick==list(range(4,len(block["ids"]),5))
                    assert {block["ids"][i] for i in pick}==set(block["priority"][:len(block["ids"])//5])
                if group==0:
                    selected=ids107[d]
                    sampled=full[:,selected]
                    matched[rep,h,d]=(sampled==truth[selected]).mean(-1)
                    raw=np.asarray(old[h]["p"])[:,0]
                    same[:,0]+=(sampled[[0,1,4,16]]==raw).sum(-1)
                    same[:,1]+=len(selected)
                initial=served[-1]
                saved.append(initial)
                for q,k in enumerate(history[:h+1]):
                    idx=groups[k]
                    mask=initial[idx]==truth[idx]
                    track[rep,q,k,h-q]=mask.mean()
                    if h==G-1 and q<h:
                        before=saved[q][idx]==truth[idx]
                        flips[rep,k]+=[sum(before & ~mask),sum(~before & mask)]
    assert next(logs,None) is None and next(originals,None) is None and np.isfinite(v).all()
    m=len(OLD)
    new=evaluate(v[m:],track[m:],flips[m:])
    new["replication"]=evaluate(v[:m],track[:m],flips[:m])
    new["matched"]=dense(matched)
    new["identity"]=same.tolist()
    new["native"]=agrees.tolist()
    new["verified"]=bool((agrees.sum(1)[:,0]/agrees.sum(1)[:,1]>=.99).all())
    return new


if __name__=="__main__":
    deliver(HERE,analyze,("last16",))
