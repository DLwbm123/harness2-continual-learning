"""Offline error partition on the sealed arms. This code never fits or changes a prediction."""
import json
import numpy as np
from seal import HERE,sealed
from labels import answers

P=HERE/"recorded"


def examine(record,truth,mode,c):
    f=record["final"]
    first=np.zeros(f.shape[:2]+(8,32),dtype=bool)
    early=np.zeros_like(first)
    late=np.zeros_like(first)
    pos=neg=0
    fp=np.zeros(4,dtype=int)
    fn=np.zeros(4,dtype=int)
    for j,order in enumerate(record["order"]):
        offset=0
        for i,t in enumerate(order):
            for d,y in enumerate(truth[t]):
                observed=f[j,:,offset:offset+y.size].reshape(4,*y.shape)
                offset+=y.size
                too_soon=(observed&~y)
                missing=(~np.logical_or.accumulate(observed,axis=1))&y
                first[j,:,i,d]=too_soon[:,0].any(-1)
                early[j,:,i,d]=too_soon.any((1,2))
                late[j,:,i,d]=missing.any((1,2))
                neg+=int((~y[0]).sum())
                pos+=int(y[0].sum())
                fp+=too_soon[:,0].sum(-1)
                fn+=missing[:,0].sum(-1)
        assert offset==f.shape[-1]
    good=~(early|late)
    with np.load(P/f"{mode}{c}.npz",allow_pickle=False) as z:
        assert np.array_equal(good,z["final"])
    result={}
    for i,label in enumerate(("J00","J01","J10","J11")):
        lost=good[:,0]&~good[:,i]
        result[label]=dict(first_false_positive=int(fp[i]),first_absent=neg,
                           first_false_negative=int(fn[i]),first_present=pos,
                           lost=int(lost.sum()),lost_early=int((lost&early[:,i]).sum()),
                           lost_first=int((lost&first[:,i]).sum()),lost_late=int((lost&late[:,i]).sum()),
                           lost_early_only=int((lost&early[:,i]&~late[:,i]).sum()))
    return result


if __name__=="__main__":
    records=sealed(True)
    truth,_,_=answers(False)
    results={}
    for (mode,c),(r,_) in records.items():
        stats=examine(r,truth[8*c:8*c+8],mode,c)
        print(mode,c,stats["J10"],"base FP",stats["J00"]["first_false_positive"])
        results[mode+str(c)]=stats
    (P/"errors.json").write_text(json.dumps(results,indent=2)+"\n")
