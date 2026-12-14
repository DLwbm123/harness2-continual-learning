"""Audit masks, controls and withdrawal without opening evaluation states."""
from pathlib import Path
import sys
import json
import numpy as np
from arms import ARMS,MASKS,FRESH,MATCHED
HERE=Path(__file__).resolve().parent
OUT=HERE.parent/"runs"/"phase134"
PREV=OUT.parent/"phase131"
sys.path.insert(0,str(HERE.parent/"phase125"))
from schedule import orders


def sealed(gt=False):
    records={}
    for n in ([134,135,136] if gt else [134,135]):
        job=OUT/str(n)
        assert (job/"exit1").read_text().strip()=="0"
        meta=json.loads((job/"complete.json").read_text())
        if n==134:
            assert meta["counts"]==[sum(p["n"] for p in meta["parts"])]
            continue
        assert meta["modes"]==(["N"] if n==135 else ["S","G"])
        assert tuple(meta["arms"])==ARMS and max(meta["checks"])<1.e-8
        counts=dict(fresh=0,matched=0,mismatches=0)
        if n==136:
            assert float((job/"run1.log").read_text().split()[1])>sealed_at
        sealed_at=meta["sealed"]
        for c in range(2):
            with np.load(job/f"pos{c}.npz",allow_pickle=False) as f:
                pos,old=f["pos"],f["old"]
            with np.load(PREV/"132"/f"pos{c}.npz",allow_pickle=False) as f:
                assert np.array_equal(old,f["pos"])
            for ids,offset,widths in ((pos,0,FRESH),(old,24,MATCHED)):
                assert (ids[:,0]==c).all()
                assert set(ids[:,1])==set(range(len(widths)))
                for i,width in enumerate(widths):
                    assert set(ids[ids[:,1]==i,2])==set(range(offset,offset+width))
            for m in meta["modes"]:
                name=f"out{m}{c}.npz"
                assert name in meta["files"]
                with np.load(job/name,allow_pickle=False) as f:
                    r={k:f[k] for k in f.files}
                assert all(np.isfinite(v).all() for v in r.values())
                assert np.array_equal(r["order"],list(orders()))
                assert r["w"].shape==(64,3,2048)
                expected=np.bincount(old[:,1])[r["order"]]
                assert np.array_equal(np.diff(r["bound"],axis=1),expected)
                assert (r["bound"][:,0]==0).all()
                with np.load(PREV/("132" if m=="N" else "133")/name,allow_pickle=False) as prior:
                    assert np.array_equal(r["masks"],prior["masks"][:,list(MASKS)])
                    for k in ("post","final"):
                        assert np.array_equal(r[k][:,[0,3]],prior[k][:,[0,6]]), (m,c,k)
                assert np.array_equal(r["stats"][...,0],r["masks"].sum(-1).transpose(0,2,1))
                assert (np.diff(r["stats"],axis=-1)<=0).all()
                assert not r["steps"][:,1:,-1].any()
                assert np.allclose(np.linalg.norm(r["w"][:,1:]-r["w"][:,0:1],axis=-1),r["norm"][:,-1])
                for k,width,n_arms in (("post",len(old),12),("final",len(old),12),
                                      ("fresh",len(pos),12),("novel",int(expected.max()),3)):
                    r[k]=np.unpackbits(r[k],axis=-1,count=width,bitorder="little").astype(bool)
                    assert r[k].shape==(64,n_arms,width)
                    if m=="S":
                        assert np.array_equal(r[k][:,0],records["N",c][0][k][:,0])
                if m!="N":
                    assert np.array_equal(pos,records["N",c][1])
                for j,b in enumerate(r["bound"]):
                    p=r["post"][j]
                    assert (p[:,:b[4]]==p[0,:b[4]]).all()
                    assert np.array_equal(p[1:3,b[4]:b[5]],p[10:12,b[4]:b[5]])
                    assert np.array_equal(p[:,b[7]:],r["final"][j,:,b[7]:])
                    if not r["stats"][j,0,0,1]:
                        assert (r["novel"][j]==r["novel"][j,0]).all()
                        assert (r["fresh"][j,10:]==r["fresh"][j,0]).all()
                counts["fresh"]+=64*3*len(pos)
                counts["matched"]+=64*3*len(old)
                records[m,c]=r,pos,old
        assert counts==meta["clean"]
    return records


if __name__=="__main__":
    print("checked",list(sealed()))
