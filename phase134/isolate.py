"""Evaluate both withheld pools in a clean CPU process with only X and W."""
from pathlib import Path
import json
import numpy as np

root=Path(__file__).resolve().parent
counts=dict(fresh=0,matched=0,mismatches=0)
for num in (131,134):
    folder=root.parent/f"trial{num}"
    with np.load(folder/"index.npz",allow_pickle=False) as f:
        rows=f["rows"]
    keep=(rows[:,6]==-1) if num==134 else (rows[:,2]>=24)
    chunks=[]
    for part in sorted(folder.glob("part0_*.npz")):
        with np.load(part,allow_pickle=False) as f:
            chunks.append(f["x"])
    states=np.concatenate(chunks)
    assert len(states)==len(rows)
    for c in range(2):
        use=keep&(rows[:,0]==c)
        x=states[use].astype(np.float64)
        ids=rows[use,1]
        for name in sorted(root.glob(f"out*{c}.npz")):
            with np.load(name,allow_pickle=False) as z:
                w=z["w"]
                assert w.shape==(64,3,2048)
                raw=(w@x.T)>=.5
                key="fresh" if num==134 else "final"
                ref=np.unpackbits(z[key][:,:3],axis=-1,count=len(x),bitorder="little")
                order=z["order"]
            if num==131:
                raw=np.stack([np.concatenate([raw[j][:,ids==t] for t in seq],axis=-1)
                              for j,seq in enumerate(order)])
            assert raw.shape==ref.shape
            counts["fresh" if num==134 else "matched"]+=raw.size
            counts["mismatches"]+=int(np.count_nonzero(raw!=ref))
print("checked",counts,flush=True)
assert not counts["mismatches"] and counts["fresh"] and counts["matched"]
(root/"clean.json").write_text(json.dumps(counts)+"\n")
