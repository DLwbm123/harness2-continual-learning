"""Verify all decisions and the prediction boundary without reference states."""
import json
import sys
from pathlib import Path
import numpy as np
from rules import NAMES,EPS

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/"runs"/"phase137"
PREV=OUT.parent/"phase134"
P=HERE/"recorded"
sys.path.insert(0,str(HERE.parent/"phase125"))
from schedule import orders


def decisions(r,m):
    z=r["log"]
    used=z[...,0]>=0
    assert z.shape==(64,4,8,7) and (z[~used]==-1).all()
    assert not (used&~r["mask"]).any()
    conflict=z[...,2]==1
    shared=used&~conflict
    assert (z[shared,3:6]==-1).all() and (z[shared,6]==1).all()
    assert np.isin(z[conflict,3:],[0,1]).all()
    assert not r["benefit"][~conflict].any()
    v=r["benefit"][conflict]
    assert np.array_equal(z[conflict,5],((v>EPS).sum(1)>=2)&(v.mean(1)>EPS))
    if m!="O":
        assert np.array_equal(z[conflict,6],z[conflict,3:6].sum(-1)>=2)
    yes=z[...,6]==1
    cols=(np.zeros_like(used),used,yes,shared,shared|((z[...,3]==1)&(z[...,4]==1)),
          shared|(z[...,5]==1),conflict&yes,shared|(conflict&~yes))
    assert np.array_equal(np.stack(cols,axis=-1).sum(2),r["counts"])
    return used,conflict,yes


def sealed(gt=False):
    records={}
    for n in ([137,138,139] if gt else [137,138]):
        job=OUT/str(n)
        assert (job/"exit1").read_text().strip()=="0"
        meta=json.loads((job/"complete.json").read_text())
        if n==137:
            assert meta["counts"]==[1337,1195,1195]
            continue
        assert meta["modes"]==(["N"] if n==138 else ["O","S","G"])
        assert tuple(meta["arms"])==NAMES and max(meta["checks"])<1.e-8
        if n==139:
            assert float((job/"run1.log").read_text().split()[1])>sealed_at
        sealed_at=meta["sealed"]
        counts=dict(fresh=0,same=0,final=0,mismatches=0)
        for c in range(2):
            with np.load(job/f"pos{c}.npz",allow_pickle=False) as z:
                pos,same,old=z["pos"],z["same"],z["old"]
            assert len(pos)==1337 and (pos[:,0]==-1).all()
            with np.load(PREV/"135"/f"pos{c}.npz",allow_pickle=False) as z:
                assert np.array_equal(same,z["pos"]) and np.array_equal(old,z["old"])
            for m in meta["modes"]:
                name=f"out{m}{c}.npz"
                assert name in meta["files"]
                with np.load(job/name,allow_pickle=False) as z:
                    r={k:z[k] for k in z.files}
                assert np.array_equal(r["order"],list(orders()))
                assert all(np.isfinite(z).all() for z in r.values())
                assert r["w"].shape==(64,3,2048)
                expected=np.bincount(old[:,1])[r["order"]]
                assert np.array_equal(np.diff(r["bound"],axis=1),expected)
                used,conflict,yes=decisions(r,m)
                prior="N" if m=="O" else m
                with np.load(PREV/("135" if prior=="N" else "136")/f"out{prior}{c}.npz",allow_pickle=False) as z:
                    assert np.array_equal(z["masks"][:,0],r["mask"])
                    assert np.array_equal(z["stats"][:,:,0,1],used.sum(-1))
                    assert np.array_equal(z["stats"][:,:,0,2],conflict.sum(-1))
                    for k,v in (("same","fresh"),("post","post"),("final","final")):
                        assert np.array_equal(r[k][:,:2],z[v][:,:2])
                    assert np.allclose(r["w"][:,:2],z["w"][:,:2],atol=1.e-8,rtol=0.)
                if m=="O":
                    ref=records["N",c][0]
                    assert np.array_equal(r["log"][...,:6],ref["log"][...,:6])
                    assert np.allclose(r["benefit"],ref["benefit"],atol=1.e-10,rtol=0.)
                if records:
                    assert np.array_equal(pos,records["N",0][1])
                for k,width in (("fresh",len(pos)),("same",len(same)),("final",len(old)),("post",len(old))):
                    r[k]=np.unpackbits(r[k],axis=-1,count=width,bitorder="little").astype(bool)
                    assert r[k].shape==(64,len(NAMES),width)
                    if k!="post":
                        counts[k]+=64*3*width
                    if m=="O":
                        ix=[0,1,3,4,5]
                        assert np.array_equal(r[k][:,ix],ref[k][:,ix])
                    if m=="S":
                        assert np.array_equal(r[k][:,0],records["N",c][0][k][:,0])
                    for j in range(64):
                        if not conflict[j].any():
                            assert (r[k][j,[2,3,4,5,7]]==r[k][j,1]).all()
                            assert np.array_equal(r[k][j,0],r[k][j,6])
                        if not (conflict[j]&yes[j]).any():
                            assert np.array_equal(r[k][j,2],r[k][j,3])
                for j,b in enumerate(r["bound"]):
                    assert (r["post"][j,:,:b[4]]==r["post"][j,0,:b[4]]).all()
                    assert np.array_equal(r["post"][j,:,b[-2]:],r["final"][j,:,b[-2]:])
                records[m,c]=r,pos,same,old
        assert counts==meta["clean"]
    return records


if __name__=="__main__":
    print("checked",list(sealed()))
