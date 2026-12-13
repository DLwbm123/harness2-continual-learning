"""Post-hoc training-only check of the fitted objective. No new validation selection."""
from evaluate import *
import torch

def verify_numeric(d,numeric,key=None):
    import fit
    torch.set_num_threads(1)
    z=torch.as_tensor(numeric["scores"]).double()
    a=torch.as_tensor(numeric["extra"]).double()
    y=torch.as_tensor(numeric["decisions"]).long()
    # Only these four-dimensional numbers are needed to reproduce the 12 coefficients.
    # Hidden representations enter affinity only and are intentionally kept on the server.
    mock=torch.zeros(len(y),1,dtype=torch.float64)
    ref=torch.as_tensor(d["ids"])
    paths,x=fit.fields(z[ref],y[ref])
    assert np.allclose(paths.numpy(),d["procedures"],atol=1.e-10,rtol=0.)
    assert np.allclose(x.numpy(),d["features"],atol=1.e-10,rtol=0.)
    assert np.array_equal(y[ref,0].numpy(),d["actual"])
    truth=[]
    maxerr=0.
    for j,ix in enumerate(d["support"]):
        b=dict(ix=ix,mask=d["mask"][j])
        rec=fit.make_unit(b,z,y,a,mock,mock[:1],j//G,j%G)
        assert np.array_equal(rec["path"].numpy(),d["path"][j])
        for t in ("mats","gram","rhs"):
            err=np.max(abs(rec[t].numpy()-d[t][j]))
            assert err<1.e-8,(j,t,err)
            maxerr=max(maxerr,float(err))
        if key is None:continue
        p,x=fit.fields(z[ix],y[ix])
        # Retrospective audit, never substituted into the update.
        value=torch.zeros(12,dtype=torch.float64)
        for k,stop in [(8,32),(32,128)]:
            b=k//8-1
            zm=x[k:stop]@rec["mats"][b]
            base=p[k:stop,:,rec["path"][b]]+zm[:,:,0]
            yr=torch.as_tensor(key[ix[k:stop]],dtype=torch.int64)
            diff=torch.nn.functional.one_hot(yr,4).double()-base
            value+=torch.einsum("qck,qc->k",zm[:,:,1:],diff)*(24./(stop-k))
        truth.append(value.numpy())
    print("CPU calibration audit, maximum absolute error",maxerr)
    return np.array(truth)

def diagnose(d,truth):
    # Use one folded-out unit per (rep, subject). Permutations have identical
    # sufficient statistics for that target. Do not count all six as independent.
    stats=[]
    for r in range(R):
        for j in range(G):
            target=r*G+j
            prior=[r*G+t for t in range(G) if t!=j]
            coeff=np.linalg.solve(np.eye(12)+d["gram"][prior].sum(0),d["rhs"][prior,:,0].sum(0))
            positions=[i for i,(_,ordr) in enumerate(streams(False)) if ordr[-1]==target]
            assert len(positions)==6 and np.allclose(coeff,d["regular"][positions,3,:,0])
            # Compare against all seven disjoint bundles of both familiar subjects
            # and the held-out subject. Each fold is descriptive, never independent.
            revisit=[a*G+k for a in range(R) if a!=r for k in range(G) if k!=j]
            unseen=[a*G+j for a in range(R) if a!=r]
            out=[]
            for u in (prior,revisit,[target],unseen):
                row=[]
                for b in (d["rhs"][:,:,0],truth):
                    diff=np.einsum("i,nij,j->n",coeff,d["gram"][u],coeff)-2*np.einsum("ni,i->n",b[u],coeff)
                    row.append(float(diff.mean()/48.))
                out.append(row)
            stats.append(out)
    v=np.asarray(stats).reshape(R,G,4,2)
    return dict(mean=v.mean((0,1)).tolist(),by_repeat=v.mean(1).tolist(),by_subject=v.mean(0).tolist(),
                improved=(v<0).sum((0,1)).tolist(),
                same_sign=(np.sign(v[:,:,:,0])==np.sign(v[:,:,:,1])).sum((0,1)).tolist())

def movement(d,key,part,curves):
    sl=slice(0,DEV*G) if part==0 else slice(DEV*G,None)
    y=np.array(key["answers"])[sl]
    domains=np.array(key["domains"])[sl]
    p=d["procedures"][sl]
    x=d["features"][sl]
    total=[]
    for r in range(R):
        for j in range(G):
            u=r*G+j
            idx=np.flatnonzero(domains==j)
            mat=d["mats"][u]
            i=next(i for i,(_,order) in enumerate(streams(False)) if order[-1]==u)
            c=d["regular"][i,3,:,0]
            base=p[idx][:,:,d["path"][u]]
            fixed=base+np.einsum("qcd,kd->qck",x[idx],mat[:,:,0])
            real=fixed+np.einsum("qcd,kdj,j->qck",x[idx],mat[:,:,1:],c)
            gt=np.eye(4)[y[idx],:,None]
            z=fixed.argmax(1)
            t=real.argmax(1)
            old=z==y[idx,None]
            new=t==y[idx,None]
            total.append([np.mean(np.sum((real-gt)**2-(fixed-gt)**2,1)),
                        (z!=t).mean()*100,(old&~new).mean()*100,(~old&new).mean()*100])
    r=np.array(total).mean(0)
    assert np.isclose(r[3]-r[2],curves["effects"]["local_rule"]["mean"])
    return dict(squared_diff=r[0],changed=r[1],lost=r[2],gained=r[3])

def reconstruct(sensor,numeric):
    """Recover analytical responses from released numbers, without model weights."""
    import fit
    torch.set_num_threads(1)
    z=torch.as_tensor(numeric["scores"]).double()
    y=torch.as_tensor(numeric["decisions"]).long()
    a=torch.as_tensor(numeric["extra"]).double()
    idx=sensor["ids"]
    # The selector's affinity is replayed, so no hidden-state vectors are needed.
    blank=torch.zeros(len(z),1,dtype=z.dtype)
    episodes=[]
    for j,(ix,m) in enumerate(zip(sensor["support"],sensor["mask"],strict=True)):
        episodes.append(fit.make_unit(dict(ix=ix,mask=m),z,y,a,blank,blank[:1],j//G,j%G))
    bank={k:torch.stack([e[k] for e in episodes]) for k in ("path","mats","gram","rhs")}
    for name,order in (("regular",fit.all_orders()),("same",fit.controls())):
        bank[name]=fit.coefficients(bank["gram"],bank["rhs"],order)
    bank["procedures"],bank["features"]=fit.fields(z[idx],y[idx])
    bank["actual"]=y[idx,0]
    d={**sensor,**fit.state(bank)}
    check_orders(d)
    return d
