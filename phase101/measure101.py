"""Paired, macro-domain statistics. No probe can feed back into a policy."""
from pathlib import Path
import numpy as np
import json
import sys
from functools import lru_cache
from plan101 import N,D,G,K,ARMS,CUTS,SEEDS,rotate,mix,native_subset,ROOT,HERE
from material101 import by_domain,targets,stream

DOMAINS = ("银行","信用卡","餐饮","家庭","交通","旅行","日常工具","工作","闲聊","元对话")


@lru_cache(None)
def indices(k,seed):
    return np.random.default_rng(seed).integers(0,k,size=(4000,k))


def ci(x, seed=1010):
    a = np.asarray(x,dtype=np.float64)
    assert a.ndim==1 and np.isfinite(a).all() and len(a)>1
    d = a[indices(len(a),seed)].mean(axis=1)
    return [float(a.mean()),*np.sort(d)[[99,3899]].tolist()]


def contrast(x,seed=1010):
    # x is [repetition,domain]. Bootstrap domains, NOT individual arrivals.
    assert x.ndim==2
    return dict(interval=ci(x.mean(0),seed),domains=x.mean(0).tolist(),
                repeats=x.mean(1).tolist(),by_repeat=ci(x.mean(1),seed))


def trends(a,seed=1010):
    # input is [repetition,prior_count,target,budget].
    assert a.ndim==4 and a.shape[1:]==(10,10,4)
    m=a[...,1:].mean(-1)
    oriented={"M":m,"L":m-a[...,0],"early":a[...,1:3].mean(-1),
              **{str(k):a[...,i] for i,k in enumerate(CUTS)}}
    rows={}
    for k,x in oriented.items():
        diff=x[:,7:].mean(1)-x[:,1:4].mean(1)
        slope=np.einsum("rhd,h->rd",x[:,1:],np.arange(-4,5)/60.)
        rows[k]=dict(long_short=contrast(diff,seed),slope=contrast(slope,seed),
                     long_reset=contrast(x[:,7:].mean(1)-x[:,0],seed),
                     last_reset=contrast(x[:,9]-x[:,0],seed),
                     by_h=x.mean((0,2)).tolist(),
                     by_h_vs_reset=[ci(v,seed) for v in (x-x[:,:1]).mean(0)])
    passed=(all(rows[k]["long_short"]["interval"][1]>0 for k in ("M","L"))
            and rows["L"]["slope"]["interval"][1]>0
            and rows["128"]["long_short"]["interval"][1]>=-.01)
    reach={}
    for tau in (.50,.70):
        passed_at=np.concatenate([a>=tau,np.ones((*a.shape[:-1],1),dtype=bool)],axis=-1)
        first=passed_at.argmax(-1)
        hit=(first[...,None]==np.arange(5))
        x=(first<4).astype(float)
        reach[str(tau)]=dict(first=hit.mean((0,2)).tolist(),
                             long_short=contrast(x[:,7:].mean(1)-x[:,1:4].mean(1),seed),
                             by_h=x.mean((0,2)).tolist())
    return dict(passed_speed=passed,curves=a.mean((0,2)).tolist(),effects=rows,threshold=reach)


def retention(r,loss_win,seed=1010):
    # r is [repeat, first position, domain, number of intervening domains].
    assert r.ndim==4 and r.shape[1:]==(G,G,G)
    for j in range(G):
        assert np.isfinite(r[:,j,:,:G-j]).all() and np.isnan(r[:,j,:,G-j:]).all()
    before=r[:,:-1,:,0]
    final=np.stack([r[:,j,:,G-j-1] for j in range(G-1)],axis=1)
    delta=(final-before).mean(1)
    bwt=contrast(delta,seed)
    levels=[]
    for g in range(1,G):
        v=r[:,:G-g,:,g]-r[:,:G-g,:,0]
        levels.append(contrast(v.mean(1),seed))
    peak=np.nanmax(r[:,:-1],axis=3)
    return dict(passed_retention=bwt["interval"][1]>=-.01, final_minus_first=bwt,
           peak_to_end=contrast((peak-final).mean(1),seed),by_lag=levels,
           early=before.mean((0,1)).tolist(),late=final.mean((0,1)).tolist(),
           lost_recovered=loss_win.sum(axis=0).tolist(), per_domain=loss_win.tolist())


def matrices(predictions, orders, probes, y, arms, seed=1010):
    """One matrix column per arm. Compare the same untouched requests before and after."""
    truth=np.asarray(y[N:])
    domains=by_domain(y[N:])
    count=len(orders)
    assert sum(map(len,domains))==D
    curves=np.full((count,G,G,len(arms),4),np.nan)
    stored=np.full((count,G,G,len(arms),G),np.nan)
    lost=np.zeros((len(arms),G,2),dtype=np.int64)
    for i,(order,v) in enumerate(zip(orders,predictions,strict=True)):
        assert v.shape==(G,1+3*G,len(arms),D) and v.dtype==np.uint8 and v.max()<K
        for roll in range(G):
            assert sorted(order)==list(range(G))
            for h,d in enumerate(rotate(order,roll)):
                ids=domains[d]
                ok=(v[roll][:,:,ids]==truth[ids])
                a=ok.mean(-1).T
                curves[i,h,d] = a[:,3*h:3*h+4]
                stored[i,h,d,:,:G-h] = a[:,3*(h+1)::3]
                if h<G-1:
                    start,end=ok[3*h+3],ok[-1]
                    lost[:,d,0]+=(start & ~end).sum(-1)
                    lost[:,d,1]+=(end & ~start).sum(-1)
        if probes is not None and i==0:
            for t,(_,m,_) in enumerate(probes):
                assert m==v[0,1+t,0,native_subset(t)].tolist()
    assert np.isfinite(curves).all()
    out={}
    for j,name in enumerate(arms):
        out[name]=trends(curves[:,:,:,j],seed)
        out[name].update(retention(stored[:,:,:,j],lost[j],seed))
    pairs={}
    for j in range(1,len(arms)):
        delta=curves[:,:,:,0]-curves[:,:,:,j]
        pairs[arms[0]+"-"+arms[j]]=dict(
            learn=contrast(delta[:,:,:,1:].mean((1,3)),seed),
            final=contrast(delta[:,:,:,3].mean(1),seed),
            interaction=contrast(delta[:,7:,:,1:].mean((1,3))-delta[:,1:4,:,1:].mean((1,3)),seed))
    return dict(arms=out,pairs=pairs)


def fidelity(checks):
    x=np.asarray(checks)
    assert x.shape==(30,3,64)
    native,cached,local=x[:,0],x[:,1],x[:,2]
    return dict(n=int(native.size),same=int((native==cached).sum()),
            pass_native=bool((native==cached).mean()>=.99),
            per_budget=[float((native[j::3]==cached[j::3]).mean()) for j in range(3)],
            actual_vs_online_matrix=float((native==local).mean()))


def verify(log,y):
    rows=iter(log)
    measured=[]
    for seed in SEEDS:
        seq=stream(seed,y)
        for r in range(G):
            for h,block in enumerate(rotate(seq,r)):
                for j,b in enumerate(block):
                    s,a,t,record,notes=next(rows)
                    assert [s,a,t]==[seed,r,3*h+j]
                    pick=record["pick"]
                    n=len(b["ids"])
                    assert len(set(pick))==len(pick)==n//5 and min(pick)>=0 and max(pick)<n
                    assert len(record["before"])==n and all(0<=p<K for p in record["before"])
                    assert notes["n"]==128*h+CUTS[j+1] and notes["purchased"]==24*h+(1,5,24)[j]
                    if t==0:
                        assert pick==[b["ids"].index(b["priority"][0])]
                    if j==2:
                        measured.append([notes["changed"],notes["reweighted"]])
    assert next(rows,None) is None
    return np.array(measured).reshape(-1,10,2).mean(0).tolist()


def assess(path):
    y=targets()
    raw=json.loads((path/"complete.json").read_text())
    rows=[json.loads(q) for q in (path/"decisions.jsonl").read_text().splitlines()]
    assert len(rows)==raw["fits"]==len(SEEDS)*G*G*3
    changes=verify(rows,y)
    orders=[mix(s) for s in SEEDS]
    v=(np.load(path/f"series{i}.npz",allow_pickle=False)["pred"] for i in range(len(SEEDS)))
    report=matrices(v,orders,raw["checks"],y,ARMS)
    report.update(fidelity=fidelity(raw["checks"]),changed=changes)
    return report


def deliver(here,fn,arms):
    import shutil
    replay=sys.argv[1:]==["replay"]
    assert replay or not sys.argv[1:]
    out=here/"recorded"
    path=out if replay else ROOT/"runs"/here.name
    result=fn(path)
    if not replay:
        out.mkdir(exist_ok=True)
        for p in [path/"complete.json",path/"decisions.jsonl",*path.glob("series*.npz")]:
            shutil.copyfile(p,out/p.name)
        (out/"summary.json").write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    else:
        assert result==json.loads((out/"summary.json").read_text())
    print("replay" if replay else "scored",result.get("fidelity"))
    for key in arms:
        r=result["arms"][key]
        print(key,r["passed_speed"],r["passed_retention"])
        print("accuracy by history in %")
        print(np.round(100*np.array(r["curves"]),2))
        for k in ("M","L","8","32","128"):
            print(k, np.round([[v*100 for v in r["effects"][k][a]["interval"]]
                         for a in ("long_short","slope","long_reset")],3).tolist())
        print("retention",np.round(100*np.array(r["final_minus_first"]["interval"]),3),
              r["lost_recovered"])


if __name__=="__main__":
    deliver(HERE,assess,ARMS)
