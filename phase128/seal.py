"""Check the independent inference replay, ordering and arm identities before scoring."""
from pathlib import Path
import sys
import json
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/"runs"/"phase128"
sys.path.insert(0,str(HERE.parent/"phase125"))
from schedule import orders

def sealed(gt=False):
    records={}
    for n in ([128,129,130] if gt else [128,129]):
        job=OUT/str(n)
        assert (job/"exit1").read_text().strip()=="0"
        meta=json.loads((job/"complete.json").read_text())
        if n==128:
            assert len(meta["parts"])==49
            assert meta["counts"]==[sum(m["n"] for m in meta["parts"] if m["k"]==k) for k in range(4)]
            continue
        check=meta["clean"]
        assert not check["mismatches"] and check["files"]==2*len(meta["modes"])
        assert meta["modes"]==(["N"] if n==129 else ["G","S","pure"])
        decisions=0
        for c in range(2):
            with np.load(job/f"pos{c}.npz",allow_pickle=False) as f:
                pos=f["pos"]
            assert (pos[:,0]==c).all() and set(pos[:,2])==set(range(16,48))
            for m in meta["modes"]:
                with np.load(job/f"out{m}{c}.npz",allow_pickle=False) as z:
                    rec={k:z[k] for k in z.files}
                assert np.array_equal(rec["order"],list(orders()))
                assert all(np.isfinite(v).all() for v in rec.values())
                assert rec["w"].shape==(64,2,2048)
                assert rec["rules"].shape==(64,8,6,16)
                assert not rec["rules"][:,0].any() and not rec["rules"][:,:,0].any()
                assert not rec["effects"][:,0,1:].any()
                expected=np.bincount(pos[:,1])[rec["order"]]
                assert np.array_equal(np.diff(rec["bound"],axis=1),expected)
                assert (rec["bound"][:,0]==0).all()
                for key in ("post","final","controls","single","prior"):
                    width=int(expected.max()) if key=="single" else len(pos)
                    rec[key]=np.unpackbits(rec[key],axis=-1,count=width,bitorder="little").astype(bool)
                assert rec["single"].shape==(64,4,4,2,int(expected.max()))
                assert rec["prior"].shape==(64,4,2,len(pos))
                assert rec["post"].shape==rec["final"].shape==rec["controls"].shape==(64,4,len(pos))
                for j,b in enumerate(rec["bound"]):
                    assert (rec["post"][j,:,:b[1]]==rec["post"][j,0,:b[1]]).all()
                    assert np.array_equal(rec["post"][j,:,b[-2]:],rec["final"][j,:,b[-2]:])
                    for s in range(1,5):
                        assert np.array_equal(rec["prior"][j,s-1,0,:b[s]],rec["final"][j,0,:b[s]])
                if m=="pure":
                    assert not rec["effects"][:,:,1:].any()
                    assert np.array_equal(rec["w"][:,0],rec["w"][:,1])
                    for key in ("post","final"):
                        assert np.array_equal(rec[key][:,:2],rec[key][:,2:])
                    for key in ("single","prior"):
                        assert np.array_equal(rec[key][...,0,:],rec[key][...,1,:])
                if m=="S":
                    assert np.array_equal(rec["w"][:,0],records["N",c][0]["w"][:,0])
                    for key in ("post","final"):
                        assert np.array_equal(rec[key][:,0],records["N",c][0][key][:,0])
                if m!="N":
                    assert np.array_equal(pos,records["N",c][1])
                if m in ("S","pure"):
                    assert np.array_equal(rec["rules"],records["G",c][0]["rules"])
                decisions+=2*64*len(pos)
                records[m,c]=rec,pos
        assert decisions==check["decisions"]
    return records

if __name__=="__main__":
    print("verified",list(sealed()))
