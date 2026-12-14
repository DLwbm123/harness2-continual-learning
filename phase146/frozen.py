"""Only frozen endpoint weights and first-service neutral inputs, no fitting or selection."""
from pathlib import Path
import numpy as np
import json
import time

ROOT=Path(__file__).resolve().parent


def recover():
    chunks=[]
    for m in json.loads((ROOT/"complete.json").read_text())["parts"]:
        with np.load(ROOT/f"part0_{m['i']:05d}.npz",allow_pickle=False) as z:
            assert json.loads(str(z["meta"]))==m
            chunks.append(z["x"])
    x=np.concatenate(chunks).astype(np.float64)
    with np.load(ROOT/"index.npz",allow_pickle=False) as z:
        idx=z["rows"]
    assert len(idx)==len(x) and np.allclose((x*x).sum(-1),1.,atol=.0001)
    for c in range(2):
        blocks=[]
        for n in (147,148):
            folder=ROOT.parent/f"trial{n}"
            assert (folder/"exit1").read_text().strip()=="0"
            with np.load(folder/f"out{c}.npz",allow_pickle=False) as z:
                blocks.append(z["w"])
        w=np.concatenate(blocks,axis=1)
        assert w.shape==(64,11,2048)
        values=w@x.T
        assert np.isfinite(values).all()
        raw=values>=.5
        assert np.array_equal(raw.reshape(-1,len(x)),w.reshape(-1,2048)@x.T>=.5)
        np.savez_compressed(ROOT/f"out{c}.npz",first=np.packbits(raw,axis=-1,bitorder="little"))
    (ROOT/"closed.json").write_text(json.dumps(dict(sealed=time.time(),predictions=raw.size*2))+"\n")


if __name__=="__main__":
    recover()
