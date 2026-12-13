"""Cross teacher and retrieval. True streams are on the diagonal only."""
from plan109 import *
from material109 import library,targets
from material101 import by_domain
from measure101 import deliver,contrast
import json
import numpy as np


def summary(y):
    return dict(means=y.mean((0,1)).tolist(),
                nine_one=contrast(y[:,:,2]-y[:,:,0]),
                nine_three=contrast(y[:,:,2]-y[:,:,1]),
                three_one=contrast(y[:,:,1]-y[:,:,0]))


def decompose(q):
    # q has axes sample, domain, teacher source, serving source.
    val=q[:,:,:,:3]
    a,b,c,d=val[:,:,0,0],val[:,:,0,2],val[:,:,2,0],val[:,:,2,2]
    teacher=((c-a)+(d-b))*.5
    bank=((b-a)+(d-c))*.5
    assert np.allclose(teacher+bank,d-a)
    return dict(real=summary(np.diagonal(val,axis1=2,axis2=3)),local=summary(q[:,:,:,3]),
        crossed=val.mean((0,1)).tolist(),teacher=contrast(teacher),bank=contrast(bank),
        interaction=contrast((d-c)-(b-a)))


def metrics(results):
    m=results[..., [1,4,16]].mean(-1)
    avg=results[...,1:].mean(-1)
    out=dict(M=m,L=m-results[...,0],dense=avg,adjusted=avg-results[...,0],
             early=results[...,1:5].mean(-1))
    out.update({str(n):results[...,i] for i,n in enumerate(POINTS)})
    for threshold in (50,70):
        success=results>=threshold/100.
        stable=np.logical_and.accumulate(success[...,::-1],axis=-1)[...,::-1]
        out["reached"+str(threshold)]=stable.any(axis=-1).astype(float)
        out["time"+str(threshold)]=np.where(stable.any(-1),STEP*stable.argmax(-1),128)
    return {k:decompose(v) for k,v in out.items()}


def analyze(path):
    y=targets()
    truth=np.asarray(y[N:])
    groups=by_domain(y[N:])
    info=json.loads((path/"complete.json").read_text())
    cold=np.asarray(info["cold"])
    assert cold.shape==(D,) and cold.min()>=0 and cold.max()<K
    assert info["n"]==D+len(SEEDS)*G*len(LEVELS)*2*16
    log=iter(json.loads(r) for r in (path/"decisions.jsonl").read_text().splitlines())
    curves=np.full((len(SEEDS),G,3,4,B+1),np.nan)
    matching=np.zeros((2,2),dtype=np.int64)
    coverage=np.empty((len(SEEDS),G,3,B))
    for rep,s in enumerate(SEEDS):
        lib=library(y,s)
        pack=np.load(path/f"series{rep}.npz",allow_pickle=False)
        loc,old=pack["local"],pack["old"]
        assert loc.shape==(G,3,B,D) and old.shape==(G,3,B+1,D)
        assert loc.max()<K and ((old<K)|(old==255)).all() and old[:,:,0].max()<K
        for t,d in enumerate(mix(s)):
            ids=groups[d]
            current=loc[t][:,:,ids]
            past=old[t][:,:,ids]
            coverage[rep,d]=(past[:,1:]==255).mean(-1)
            cross=np.where(past[None,:,1:]==255,current[:,None],past[None,:,1:])
            curves[rep,d,:,:3,0]=(past[:,0]==truth[ids]).mean(-1)
            curves[rep,d,:,3,0]=(cold[ids]==truth[ids]).mean()
            curves[rep,d,:,:3,1:]=(cross==truth[ids]).mean(-1)
            curves[rep,d,:,3,1:]=(current==truth[ids]).mean(-1)
            for j,k in enumerate(LEVELS):
                a,b,c,theta,samples=next(log)
                assert [a,b,c]==[s,t,k] and len(theta)==12 and np.isfinite(theta).all()
                units=itinerary(lib,t,k)
                assert units[-2]==lib[t-1][0] and units[-1]==lib[t][0]
                assert sum(len(q["ids"])//5 for u in units for q in u)==240
                for m,(step,record) in enumerate(zip((4,16),samples,strict=True)):
                    offset,native,reported=record
                    assert offset==(((rep*G*3+t*3+j)*2+m)*73+11)%(D//16)*16
                    window=slice(offset,offset+16)
                    z=old[t,j,step,window]
                    output=np.where(z==255,loc[t,j,step-1,window],z)
                    assert reported==output.tolist() and len(native)==16
                    matching[m]+=[sum(u==v for u,v in zip(native,reported,strict=True)),16]
    assert next(log,None) is None and np.isfinite(curves).all()
    effects=metrics(curves)
    passed={}
    for subset in ["real","local"]:
        t=effects["time50"][subset]
        r=effects["reached50"][subset]
        passed[subset]=bool(t["nine_one"]["interval"][2]<0 and r["nine_one"]["interval"][1]>=-.01
                     and t["means"]==sorted(t["means"],reverse=True))
    return dict(arms={},effects=effects,time_pass=passed,selected=coverage.mean((0,1)).tolist(),
                match=matching.tolist(),verified=bool(matching[:,0].sum()/matching[:,1].sum()>=.99))


if __name__=="__main__":
    deliver(HERE,analyze,())
