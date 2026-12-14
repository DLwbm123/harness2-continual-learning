"""Recover deployed predictions in a new CPU process, without training or judge inputs."""
from pathlib import Path
import json
import numpy as np

root=Path(__file__).resolve().parent
counts=dict(second=0,new=0,fresh=0,prior=0,same=0,final=0,mismatches=0)
for n,key in ((146,"second"),(143,"new"),(140,"fresh"),(137,"prior"),(134,"same"),(131,"final")):
    folder=root.parent/f"trial{n}"
    with np.load(folder/"index.npz",allow_pickle=False) as z:
        rows=z["rows"]
    if n==137:
        rows=rows[rows[:,0]<0]
    chunks=[]
    for part in sorted(folder.glob("part0_*.npz")):
        with np.load(part,allow_pickle=False) as z:
            chunks.append(z["x"])
    states=np.concatenate(chunks)
    assert len(rows)==len(states)
    for c in (0,1):
        use=(rows[:,0]==(-1 if n in (137,140,143,146) else c))
        if n==134:
            use&=rows[:,6]==-1
        if n==131:
            use&=rows[:,2]>=24
        x=states[use].astype(np.float64)
        ids=rows[use,1]
        for name in (root/f"out{c}.npz",):
            with np.load(name,allow_pickle=False) as z:
                w=z["w"]
                assert w.shape in ((64,3,2048),(64,8,2048))
                raw=(w@x.T)>=.5
                ref=np.unpackbits(z[key],axis=-1,count=len(x),bitorder="little")
                order=z["order"]
            if n==131:
                raw=np.stack([np.concatenate([raw[j][:,ids==t] for t in seq],axis=-1)
                              for j,seq in enumerate(order)])
            assert raw.shape==ref.shape
            counts[key]+=raw.size
            counts["mismatches"]+=int(np.count_nonzero(raw!=ref))
print("checked",counts,flush=True)
assert not counts["mismatches"] and min(counts[k] for k in ("second","new","fresh","prior","same","final"))>0
(root/"clean.json").write_text(json.dumps(counts)+"\n")
