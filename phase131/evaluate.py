"""Score only sealed, position-checked outputs. Export task-masked success flags."""
import time
import json
import numpy as np
from seal import OUT,HERE,sealed,NTEST
from labels import answers
from policy import ARMS,JOINT

P=HERE/"recorded"


def score(r,pos,truth,c):
    expected=np.array([[c,t,d+24,i,j] for t in range(8)
                       for d,y in enumerate(truth[t]) for i,j in np.ndindex(y.shape)])
    assert np.array_equal(pos,expected)
    widths=[sum(y.size for y in t) for t in truth]
    def check(p,t):
        assert p.shape[-1]==widths[t]
        hits=np.zeros((*p.shape[:-1],32),dtype=bool)
        start=0
        for d,y in enumerate(truth[t]):
            x=p[...,start:start+y.size].reshape(p.shape[:-1]+y.shape)
            hits[...,d]=(np.maximum.accumulate(x,axis=-2)==y).all(axis=(-1,-2))
            start+=y.size
        assert start==widths[t] and len(truth[t])==NTEST[t]
        return hits
    main=np.zeros((64,2,len(ARMS)+1,8,32),dtype=bool)
    unseen=np.zeros((64,2,32),dtype=bool)
    for j,order in enumerate(r["order"]):
        b=r["bound"][j]
        preds=np.stack([r[k][j] for k in ("post","final")])
        for i,t in enumerate(order):
            main[j,:,:,i]=check(preds[...,b[i]:b[i+1]],t)
        u=order[5]
        unseen[j]=check(r["unseen"][j,:,:widths[u]],u)
    data={k:r[k] for k in ("order","effects","masks","old","change")}
    data.update(post=main[:,0],final=main[:,1],unseen=unseen,counts=NTEST,
                weight_change=np.linalg.norm(r["w"][:,1]-r["w"][:,0],axis=-1))
    return data


def main():
    records=sealed(True)
    train=json.loads((OUT/"train_audit.json").read_text())
    clean={}
    for j in (132,133):
        meta=json.loads((OUT/str(j)/"complete.json").read_text())
        clean[str(j)]={k:meta[k] for k in ("clean","coverage","checks")}
        assert (meta["sealed"]<train["start"])==(j==132)
    trainloc=json.loads((OUT/"train_ids.json").read_text())
    testloc=json.loads((OUT/"local_ids.json").read_text())
    assert len({(x[0],x[1]) for g in trainloc+testloc for x in g})==832
    assert meta["sealed"]<time.time()
    truth,_,audit=answers(False)
    assert audit["dialogues"]==448
    P.mkdir(exist_ok=True)
    for (mode,c),(rec,pos) in records.items():
        out=score(rec,pos,truth[c*8:c*8+8],c)
        np.savez_compressed(P/f"{mode}{c}.npz",**out)
    train.pop("start")
    result=dict(training=train,evaluation=audit,validation=clean,
                training_after_N_seal=True,evaluation_after_all_sealed=True,train_test_overlap=0)
    print(train,audit)
    (P/"audit.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
