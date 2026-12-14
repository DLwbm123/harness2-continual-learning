"""Read held-out state only after prediction checks. Export success flags and aggregate changes."""
from pathlib import Path
import time
import json
import numpy as np
from seal import OUT,HERE,sealed
from labels import answers

PUBLIC=HERE/"recorded"


def score(inputs,pos,truth,c):
    expected=np.array([[c,t,d+16,i,j] for t in range(8)
                       for d,y in enumerate(truth[t]) for i,j in np.ndindex(y.shape)])
    assert np.array_equal(pos,expected)
    widths=[sum(y.size for y in t) for t in truth]

    def verify(p,t):
        assert p.shape[-1]==widths[t]
        result=np.zeros((*p.shape[:-1],32),dtype=bool)
        start=0
        for d,y in enumerate(truth[t]):
            x=p[...,start:start+y.size].reshape(p.shape[:-1]+y.shape)
            result[...,d]=(np.maximum.accumulate(x,axis=-2)==y).all(axis=(-1,-2))
            start+=y.size
        assert start==p.shape[-1]
        return result

    out={k:inputs[k] for k in ("order","effects")}
    out["norm_change"]=np.linalg.norm(inputs["w"][:,1]-inputs["w"][:,0],axis=-1)
    main=np.zeros((64,3,4,8,32),dtype=bool)
    single=np.zeros((64,4,4,2,32),dtype=bool)
    prior=np.zeros((64,4,2,4,32),dtype=bool)
    for j,seq in enumerate(inputs["order"]):
        b=inputs["bound"][j]
        all_preds=np.stack([inputs[k][j] for k in ("post","final","controls")])
        for i,t in enumerate(seq):
            sl=slice(b[i],b[i+1])
            main[j,:,:,i]=verify(all_preds[...,sl],t)
            for s in range(i+1,5):
                prior[j,s-1,:,i]=verify(inputs["prior"][j,s-1,:,sl],t)
        for s in range(1,5):
            for h in range(4):
                t=seq[s+int(h==3)]
                single[j,s-1,h]=verify(inputs["single"][j,s-1,h,:,:widths[t]],t)
    out.update(post=main[:,0],final=main[:,1],controls=main[:,2],single=single,prior=prior)
    return out


def main():
    records=sealed(True)
    train=json.loads((OUT/"train_audit.json").read_text())
    clean={}
    for j in (129,130):
        meta=json.loads((OUT/str(j)/"complete.json").read_text())
        clean[str(j)]=meta["clean"]
        assert (meta["sealed"]<train["start"])==(j==129)
    trainloc=json.loads((OUT/"train_ids.json").read_text())
    testloc=json.loads((OUT/"local_ids.json").read_text())
    assert len({(x[0],x[1]) for g in trainloc+testloc for x in g})==768
    when=time.time()
    assert meta["sealed"]<when
    truth,_,audit=answers(False)
    assert audit["dialogues"]==512
    PUBLIC.mkdir(exist_ok=True)
    for (mode,c),(rec,pos) in records.items():
        out=score(rec,pos,truth[c*8:c*8+8],c)
        np.savez_compressed(PUBLIC/f"{mode}{c}.npz",**out)
    result=dict(training=train,evaluation=audit,independent_replay=clean,
                training_after_N_seal=True,evaluation_after_all_sealed=True,
                train_test_overlap=0)
    result["training"].pop("start")
    print(result)
    (PUBLIC/"audit.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
