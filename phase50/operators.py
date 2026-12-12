"""Learn an additive readout from the covariance of routing and local document features."""
import math
import torch

BLOCKS={
    "shared":("h",),
    "pool":("h","m"),
    "mass":("h","m","mass"),
    "rolled":("h","m","rolled"),
    "active":("h","m","active"),
}


def features(x,g,needed):
    """Only the abstract. Preserve its token order for the predefined permutation control."""
    assert len(g)==len(x)>0
    x=x.float()
    m=x.mean(0)
    out={"m":m}
    if "mass" in needed:
        out["mass"]=g.mean(0)
    if "active" in needed or "rolled" in needed:
        centered=x-m
        if "active" in needed:
            out["active"]=((g.T@centered)/len(x)).flatten()
        if "rolled" in needed:
            out["rolled"]=((g.roll(len(x)//2,dims=0).T@centered)/len(x)).flatten()
    return out


def norm(block):
    # Avoid a full-size temporary squared matrix.
    return float(torch.linalg.vector_norm(block)/math.sqrt(len(block)))


def fit(blocks,scales,name,target):
    names=BLOCKS[name]
    k=len(names)
    a=target.new_zeros((len(target),len(target)))
    for n in names:
        x=blocks[n]
        a.addmm_(x,x.T,alpha=1./(k*scales[n]**2))
    a.diagonal().add_(.01)
    y=torch.cholesky_solve(target[:,None],torch.linalg.cholesky(a)).flatten()
    # Fold both normalizations into the coefficient of the unscaled runtime feature.
    w={n:(blocks[n].T@y)/(k*scales[n]**2) for n in names}
    assert all(torch.isfinite(t).all() for t in w.values())
    return w


def scores(blocks,coefs):
    return sum(blocks[n]@w for n,w in coefs.items())


def batched(blocks,coefs,op):
    # Apply the installed operators after the menu has already made the selection.
    return sum((blocks[n]*w.index_select(0,op)).sum(1) for n,w in coefs.items())


def pack(rows):
    return {key:torch.stack([r[key] for r in rows]) for key in rows[0]}
