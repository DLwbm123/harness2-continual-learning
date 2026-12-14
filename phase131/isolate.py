"""Replay both unaided arms using only a neutral feature and a readout vector."""
from pathlib import Path
import json
import numpy as np

root=Path(__file__).resolve().parent
source=root.parent/"trial131"
with np.load(source/"index.npz",allow_pickle=False) as z:
    rows=z["rows"][:,:3]
parts=[]
for path in sorted(source.glob("part0_*.npz")):
    with np.load(path,allow_pickle=False) as z:
        parts.append(z["x"])
features=np.concatenate(parts)
assert features.shape==(len(rows),2048)
counts=dict(files=0,decisions=0,mismatches=0)
for c in range(2):
    test=(rows[:,0]==c)&(rows[:,2]>=24)
    x=features[test].astype(np.float64)
    idx=rows[test,1]
    for path in sorted(root.glob(f"out*{c}.npz")):
        with np.load(path,allow_pickle=False) as z:
            w=z["w"]
            assert w.shape==(64,2,2048)
            raw=(w@x.T)>=.5
            # Match positions after prediction. No rules, teacher or other views used.
            order=z["order"]
            recorded=np.unpackbits(z["final"][:,[0,6]],axis=-1,count=len(x),bitorder="little")
        for j,seq in enumerate(order):
            actual=np.concatenate([raw[j][:,idx==k] for k in seq],axis=1)
            assert actual.shape==recorded[j].shape
            counts["decisions"]+=actual.size
            counts["mismatches"]+=int(np.count_nonzero(actual!=recorded[j]))
        counts["files"]+=1
print("verified",counts,flush=True)
assert counts["mismatches"]==0 and counts["files"] in (2,4)
(root/"clean.json").write_text(json.dumps(counts)+"\n")
