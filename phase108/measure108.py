"""Paired sample efficiency. Keep unsuccessful trajectories in each denominator."""
from plan108 import *
from material108 import sequence
from material101 import by_domain,targets
from measure101 import contrast,trends,retention,deliver
import numpy as np
import json


def summarize(z):
    assert z.shape[1:]==(G,G)
    return dict(means=z.mean((0,2)).tolist(),
                long_short=contrast(z[:,7:].mean(1)-z[:,1:4].mean(1)),
                slope=contrast(np.einsum("rhd,h->rd",z[:,1:],np.arange(-4,5)/60.)),
                long_zero=contrast(z[:,7:].mean(1)-z[:,0]))


def time_to(a,threshold):
    # a spans k = 0,8,...,128 observations. Unsuccessful trajectories stay censored.
    hit=a>=threshold
    stable=np.logical_and.accumulate(hit[...,::-1],axis=-1)[...,::-1]
    def observe(q):
        success=q.any(-1)
        time=np.where(success,q.argmax(-1)*STEP,128)
        return dict(count=summarize(time),achieved=summarize(success.astype(float)))
    return dict(first=observe(hit),stable=observe(stable))


def dense(a):
    q=trends(a[..., [0,1,4,16]])
    q["all_budgets"]=a.mean((0,2)).tolist()
    q["per_point"]=[summarize(x) for x in np.moveaxis(a,-1,0)]
    q["before32"]=summarize(a[...,1:5].mean(-1))
    q["mean_dense"]=summarize(a[...,1:].mean(-1))
    q["adjusted_dense"]=summarize(a[...,1:].mean(-1)-a[...,0])
    q["until"]={str(t):time_to(a,t/100) for t in (50,70)}
    m=q["until"]["50"]["stable"]
    q["earlier"]=(m["count"]["long_short"]["interval"][2]<0 and m["count"]["slope"]["interval"][2]<0
                and m["achieved"]["long_short"]["interval"][1]>=-.01)
    return q


def analyze(path):
    y=targets()
    truth=np.asarray(y[N:])
    groups=by_domain(y[N:])
    info=json.loads((path/"complete.json").read_text())
    cold=np.asarray(info["cold"])
    assert cold.shape==(D,) and cold.min()>=0 and cold.max()<K
    assert info["n"]==D+len(SEEDS)*G*B*16
    entries=iter(json.loads(r) for r in (path/"decisions.jsonl").read_text().splitlines())
    curve=np.full((len(SEEDS),G,G,len(ARMS),B+1),np.nan)
    prev=np.full((len(SEEDS),G,G,G),np.nan)
    flips=np.zeros((G,2),dtype=np.int64)
    valid=np.zeros((B,2),dtype=np.int64)
    jx=np.arange(D)
    for rep,s in enumerate(SEEDS):
        seq=sequence(s,y)
        pack=np.load(path/f"series{rep}.npz",allow_pickle=False)
        local,fixed,which=(pack[k] for k in ("local","fixed","route"))
        assert local.shape==(G,G,B,D) and fixed.shape==(G,B,D) and which.shape==(G,G,B,4,D)
        assert all(v.dtype==np.uint8 for v in (local,fixed,which)) and max(local.max(),fixed.max())<K
        expanded=[[p for block in u for p,_ in prefixes(block)] for u in seq]
        for r in range(G):
            initial=np.broadcast_to(cold,(len(ARMS),D))
            history=rotate(mix(s),r)
            memorized=[]
            for h,d in enumerate(history):
                i=(r+h)%G
                ids=groups[d]
                curve[rep,h,d,:,0]=(initial[:,ids]==truth[ids]).mean(1)
                for t,p in enumerate(expanded[i]):
                    a,b,c,e,pick,sample=next(entries)
                    assert [a,b,c,e]==[s,r,h,t] and pick==list(range(4,len(p["ids"]),5))
                    assert {p["ids"][j] for j in pick}==set(p["priority"][:len(p["ids"])//5])
                    rts=which[r,h,t]
                    assert rts.max()<=h
                    loc=local[r,h,t]
                    bank=np.concatenate([local[r,:h,-1],loc[None]],axis=0)
                    chosen=bank[rts,jx]
                    choices=np.concatenate([fixed[rotate(list(range(G)),r)[:h],-1],
                                            fixed[i,t][None]],axis=0)
                    static=choices[rts[0],jx]
                    result=np.stack([chosen[0],loc,static,*chosen[1:]])
                    curve[rep,h,d,:,t+1]=(result[:,ids]==truth[ids]).mean(1)
                    if r==0:
                        pos,native,terminal=sample
                        assert pos==((rep*G*B+h*B+t)*73+11)%(D//16)*16
                        assert len(native)==len(terminal)==16 and terminal==chosen[0,pos:pos+16].tolist()
                        valid[t]+=[sum(x==y for x,y in zip(native,terminal,strict=True)),16]
                    else:
                        assert sample is None
                initial=result.copy()
                initial[1]=cold
                memorized.append(result[0])
                for q,k in enumerate(history[:h+1]):
                    g=groups[k]
                    tail=result[0,g]==truth[g]
                    prev[rep,q,k,h-q]=tail.mean()
                    if h==G-1 and q<h:
                        head=memorized[q][g]==truth[g]
                        flips[k]+=[sum(head & ~tail),sum(tail & ~head)]
    assert next(entries,None) is None and np.isfinite(curve).all()
    report={a:dense(curve[:,:,:,j]) for j,a in enumerate(ARMS)}
    report["last16"].update(retention(prev,flips))
    passed=valid[:,0].sum()/valid[:,1].sum()>=.99
    return dict(arms=report,match=valid.tolist(),verified=bool(passed),
                calibrated_minus_fixed=summarize((curve[:,:,:,0,1:]-curve[:,:,:,2,1:]).mean(-1)))


if __name__=="__main__":
    deliver(HERE,analyze,("last16",))
