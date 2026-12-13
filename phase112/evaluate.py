"""Observer-only decision replay. No fitted coefficient or selector reads the key."""
from design import *
import json
import numpy as np
from functools import lru_cache
from collections import Counter
import time
import shutil
import sys

M=len(MODES)
A=len(ARMS)
FROZEN,HARNESS,INDEPENDENT,CURRENT,FIXED,NULL,LOCAL,LOCAL0=range(A)
USED=[FROZEN,HARNESS,INDEPENDENT,CURRENT,FIXED,NULL]
H=G-1

def streams(matched):
    for r in range(R):
        if matched:
            for t in range(G):
                for k in range(G):
                    if t!=k:yield r,tuple(((r+d)%R)*G+k for d in (2,1,0))+(r*G+t,)
        else:
            for seq in ORDERS:yield r,tuple(r*G+j for j in seq)

def window(aff,orders):
    # Sort only by the prescribed arrival IDs. A causal sum ends at the current item.
    n=orders.shape[-1]
    assert orders.shape==(M,n) and np.all(np.sort(orders,axis=1)==np.arange(n))
    cs=aff[:,:,orders].cumsum(axis=-1)
    cs[...,16:]-=cs[...,:-16].copy()
    inverse=orders.argsort(axis=1)
    return np.take_along_axis(cs,inverse[None,None],axis=-1).transpose(0,2,1,3)

def predict(d,stage,theta,x,p):
    # raw / arithmetic pool / geometric pool / vote; then base, real and shuffled residuals.
    mat=d["mats"][stage]
    flow=d["path"][stage]
    q=len(x)
    w0=mat[:,:,0:1]
    w=np.concatenate([w0,w0+mat[:,:,1:]@theta],2)
    residual=np.einsum("ncd,kdt->nckt",x,w,optimize=False)
    assert residual.shape==(q,4,16,3) and np.isfinite(residual).all()
    base=p[:,:,flow]
    raw=base.argmax(axis=1).T
    adjusted=(base[:,:,:,None]+residual).argmax(axis=1).transpose(1,0,2)
    return np.concatenate([raw[:,:,None],adjusted],axis=2).astype(np.uint8)

def blank(cold,fixed):
    z=np.broadcast_to(cold[:,None],(len(cold),A)).copy().astype(np.uint8)
    z[:,FIXED]=fixed
    return z

def views(old,local,chosen,base):
    # [arrival mode, time, item, branch]. All arms share the same decisions about routing.
    z=np.broadcast_to(base,(M,17,*base.shape)).copy()
    pack=z[:,:,:,1:4]
    pack[:,0]=old[:,:,:3]
    z[:,0,:,NULL]=old[:,:,3]
    end=np.where(chosen[:,:,:,None],local[None],old[:,None,:,:])
    pack[:,1:]=end[:,:,:,:3]
    z[:,1:,:,NULL]=end[:,:,:,3]
    z[:,1:,:,LOCAL]=local[None,:,:,2]
    z[:,1:,:,LOCAL0]=local[None,:,:,1]
    return z

def check_orders(d):
    assert d["support"].shape==(32,128) and len(np.unique(d["support"]))==4096
    assert len(np.unique(d["ids"]))==1024 and not np.intersect1d(d["support"],d["ids"]).size
    assert (d["mask"].sum(-1)==2).all() and d["path"].min()>=0 and d["path"].max()<4
    assert np.allclose(d["procedures"].sum(axis=1),1) and np.isfinite(d["features"]).all()
    for tag in ("regular","same"):
        trials=list(streams(tag=="same"))
        assert d[tag].shape==(len(trials),G,12,2)
        for pos,(_,order) in enumerate(trials):
            assert len(set(order))==G
            gram=np.eye(12)
            rhs=np.zeros((12,2))
            for j,ix in enumerate(order):
                assert np.max(np.abs(gram@d[tag][pos,j]-rhs))<1.e-8
                gram+=d["gram"][ix]
                rhs+=d["rhs"][ix]

def run(d,ref,key,part,matched=False):
    n=(DEV,HOLD)[part]
    sl=slice(0,DEV*G) if part==0 else slice(DEV*G,None)
    idx=d["ids"][sl]
    y=np.array(key["answers"])[sl]
    domain=np.array(key["domains"])[sl]
    assert len(y)==n*G and np.array_equal(idx,ref["ids"])
    ids=[np.where(domain==j)[0] for j in range(G)]
    assert all(len(z)==n for z in ids)
    inv={int(a):i for i,a in enumerate(idx)}
    x=d["features"][sl]
    p=d["procedures"][sl]
    base=blank(d["actual"][sl],p[:,:,1].argmax(1))
    aff=d["aff"][:,:,sl]
    repeat=3 if matched else 6
    cnt=np.zeros((R,G,G),int)
    correct=np.zeros((M,R,G,G,17,A,n),np.int16)
    coverage=np.zeros((M,R,G,G,16,n),np.int16)
    keep=np.zeros((M,R,G-1,G,A,n),np.int16)
    retained=np.zeros_like(keep)
    swaps=np.zeros((M,G-1,A,2),int)
    exposure=np.zeros((M,G-1,4),int)
    byroute=np.zeros((M,G-1,2,2),int)
    last=-1
    for no,(r,seq) in enumerate(streams(matched)):
        if last!=r:
            order=np.array([[inv[v] for v in row] for row in ref["orders"][r]])
            weights=window(aff,order)
            last=r
        old=np.broadcast_to(base[None,:,[HARNESS,INDEPENDENT,CURRENT,NULL]],(M,len(idx),4)).copy()
        winner=np.full((M,len(idx)),-1)
        best=np.full((M,len(idx)),-np.inf)
        memories=[]
        for j,unit in enumerate(seq):
            t=unit%G
            this=ids[t]
            theta=d["same" if matched else "regular"][no,j]
            inferred=predict(d,unit,theta,x,p)
            chosen=weights[unit]>best[:,None,:]
            if j==0:assert chosen.all() and np.array_equal(inferred[:,:,1],inferred[:,:,2])
            if not matched or j==G-1:
                z=views(old[:,this],inferred[:,this],chosen[:,:,this],base[this])
                ok=z==y[this][None,None,:,None]
                correct[:,r,j,t]+=ok.transpose(0,1,3,2)
                coverage[:,r,j,t]+=chosen[:,:,this]
                cnt[r,j,t]+=1
                if not matched and j<H:
                    keep[:,r,j,t]+=ok[:,-1].transpose(0,2,1)
            # Use the current readout only when it wins. All old values are sealed.
            now=chosen[:,-1]
            old=np.where(now[:,:,None],inferred[None,-1],old)
            winner=np.where(now,unit,winner)
            best=np.maximum(best,weights[unit,:,-1])
            if matched and j<H:continue
            assert np.array_equal(z[:,-1,:,[HARNESS,INDEPENDENT,CURRENT,NULL]].transpose(1,2,0),
                                    old[:,this])
            memories.append((t,z[:,-1].copy(),winner[:,this].copy()))
        if matched:continue
        for j,(t,first,before) in enumerate(memories[:-1]):
            this=ids[t]
            final=first.copy()
            final[:,:,[HARNESS,INDEPENDENT,CURRENT,NULL]]=old[:,this]
            a=first==y[None,this,None]
            b=final==y[None,this,None]
            retained[:,r,j,t]+=b.transpose(0,2,1)
            changed=before!=winner[:,this]
            flips=(first[:,:,CURRENT]!=final[:,:,CURRENT])
            assert not (flips&~changed).any()
            drop=a&~b
            restore=~a&b
            swaps[:,j,:,0]+=drop.sum(axis=1)
            swaps[:,j,:,1]+=restore.sum(axis=1)
            exposure[:,j]+=np.stack([changed.sum(1),flips.sum(1),
                (before==seq[j]).sum(1),(winner[:,this]==seq[j]).sum(1)],1)
            for value in range(2):
                group=(before==seq[j]) if value else (before!=seq[j])
                byroute[:,j,value]+=np.stack([(drop[:,:,CURRENT]&group).sum(1),
                                             (restore[:,:,CURRENT]&group).sum(1)],1)
    if matched:assert (cnt[:,-1]==repeat).all() and not cnt[:,:-1].any()
    else:
        assert (cnt==repeat).all()
        assert (correct[:,:,:,:,0,FROZEN]==correct[:,:,:,:,-1,FROZEN]).all()
        assert (correct[:,:,0,:,:,CURRENT]==correct[:,:,0,:,:,INDEPENDENT]).all()
        assert (correct[:,:,:,:,:,FROZEN]==correct[:,:,:,:,0:1,FROZEN]).all()
        assert (keep==correct[:,:,:H,:,-1]).all()
        assert np.all((retained-keep).sum((1,3,5))==swaps[:,:,:,1]-swaps[:,:,:,0])
    return dict(correct=correct,coverage=coverage,keep=keep,retained=retained,swaps=swaps,
                exposure=exposure,byroute=byroute,repeat=repeat)

def data(private):
    if private:
        p=DIR.parent/"phase113"
        d=dict(np.load(p/"study.npz",allow_pickle=False))
        test=json.loads((DIR/"schedule.json").read_text())["tests"]
        src=json.loads((DIR/"labels.json").read_text())
        roles=np.asarray(src["role"])
        y=np.asarray(src["y"])
        assert np.array_equal(roles[d["support"],1],np.arange(R*G)[:,None]//G+np.zeros((1,N)))
        assert np.array_equal(roles[d["support"],0],np.arange(R*G)[:,None]%G+np.zeros((1,N)))
        assert np.take_along_axis(d["mask"],y[d["support"]][...,None],axis=2).all()
        assert (roles[d["ids"][:DEV*G],1]==-1).all() and (roles[d["ids"][DEV*G:],1]==-2).all()
        key=dict(answers=y[d["ids"]].tolist(),domains=roles[d["ids"],0].tolist(),tests=test)
    else:
        from diagnose import reconstruct
        p=HERE/"recorded"
        sensor=dict(np.load(p/"routing.npz",allow_pickle=False))
        numeric=dict(np.load(p/"numeric.npz",allow_pickle=False))
        d=reconstruct(sensor,numeric)
        key=json.loads((p/"observer.json").read_text())
    check_orders(d)
    return d,key

def collect():
    d,key=data(True)
    for part in range(2):
        for m in (False,True):
            t=time.monotonic()
            a=run(d,key["tests"][part],key,part,m)
            np.savez_compressed(DIR/f"derived{part}{int(m)}.npz",**a)
            v=a['correct'].mean(axis=(1,3,6))/a["repeat"]
            print(part,m,round(time.monotonic()-t,2),"seconds",flush=True)
            print(np.round(v[0,-1,1:].mean(axis=0)*100,3),flush=True)
            if not m:
                print('all',np.round(v[0,:,1:].mean(axis=1)*100,3),flush=True)
                print('retention',np.round((a["retained"][0]-a["keep"][0]).mean((0,1,2,4))/6*100,3),flush=True)
