"""Check all raw predictions and the time boundary without opening held-out annotations."""
from pathlib import Path
import sys
import json
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/"runs"/"phase131"
sys.path.insert(0,str(HERE.parent/"phase125"))
from schedule import orders
from policy import ARMS,JOINT,decisions

NTEST=np.asarray((32,32,32,32,32,24,24,16))


def sealed(gt=False):
    records={}
    for n in ([131,132,133] if gt else [131,132]):
        job=OUT/str(n)
        assert (job/"exit1").read_text().strip()=="0"
        meta=json.loads((job/"complete.json").read_text())
        if n==131:
            assert meta["counts"]==[sum(m["n"] for m in meta["parts"] if m["k"]==k) for k in range(4)]
            assert meta["counts"][0]==meta["counts"][1]==meta["counts"][3]
            continue
        check=meta["clean"]
        assert not check["mismatches"] and check["files"]==2*len(meta["modes"])
        assert tuple(meta["arms"])==ARMS and max(meta["checks"])<1.e-8
        assert meta["modes"]==(["N"] if n==132 else ["G","S"])
        computed=0
        for c in range(2):
            with np.load(job/f"pos{c}.npz",allow_pickle=False) as f:
                pos=f["pos"]
            assert (pos[:,0]==c).all()
            for t in range(8):
                assert set(pos[pos[:,1]==t,2])==set(range(24,24+NTEST[t]))
            for m in meta["modes"]:
                name=f"out{m}{c}.npz"
                assert name in meta["files"]
                with np.load(job/name,allow_pickle=False) as z:
                    r={k:z[k] for k in z.files}
                assert np.array_equal(r["order"],list(orders()))
                assert all(np.isfinite(v).all() for v in r.values())
                assert r["w"].shape==(64,2,2048)
                assert r["shifts"].shape==(64,8,len(ARMS),16)
                assert not r["shifts"][:,0].any() and not r["shifts"][:,:,0].any()
                assert not r["shifts"][:,:4,2:].any() and not r["effects"][:,:4,2:,1:].any()
                expected=np.bincount(pos[:,1])[r["order"]]
                assert np.array_equal(np.diff(r["bound"],axis=1),expected)
                assert (r["bound"][:,0]==0).all()
                for key in ("post","final","unseen"):
                    width=int(expected.max()) if key=="unseen" else len(pos)
                    r[key]=np.unpackbits(r[key],axis=-1,count=width,bitorder="little").astype(bool)
                assert r["unseen"].shape==(64,2,int(expected.max()))
                assert r["post"].shape==r["final"].shape==(64,len(ARMS)+1,len(pos))
                for j,b in enumerate(r["bound"]):
                    masks,values=decisions(r["old"][j],r["change"][j],c,j)
                    assert np.array_equal(masks,r["masks"][j])
                    assert np.allclose(values,r["scores"][j],atol=1.e-12,rtol=0.)
                    assert (r["post"][j,2:,:b[4]]==r["post"][j,0,:b[4]]).all()
                    assert np.array_equal(r["post"][j,JOINT,b[4]:b[5]],r["post"][j,-1,b[4]:b[5]])
                    assert np.array_equal(r["post"][j,:,b[-2]:],r["final"][j,:,b[-2]:])
                    if not masks[JOINT].any():
                        assert np.array_equal(r["final"][j,0],r["final"][j,JOINT])
                    if not masks[JOINT,0].any():
                        assert np.array_equal(r["final"][j,0],r["final"][j,-1])
                        assert np.array_equal(r["unseen"][j,0],r["unseen"][j,1])
                if m=="S":
                    assert np.array_equal(r["w"][:,0],records["N",c][0]["w"][:,0])
                    for key in ("post","final","unseen"):
                        assert np.array_equal(r[key][:,0],records["N",c][0][key][:,0])
                if m!="N":
                    assert np.array_equal(pos,records["N",c][1])
                    assert np.array_equal(r["final"][:,2:4],r["final"][:,4:6])
                computed+=2*64*len(pos)
                records[m,c]=r,pos
        assert computed==check["decisions"]
    return records


if __name__=="__main__":
    print("checked",list(sealed()))
