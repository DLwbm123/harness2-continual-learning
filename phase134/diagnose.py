"""Local post hoc audit of changes to the predicted time of first provision."""
import json
import numpy as np
from evaluate import P,answers,sealed
from arms import ARMS,FRESH


def times(pred,truth):
    width=pred.shape[:2]
    early=np.zeros(width,dtype=int)
    late=early.copy()
    first=early.copy()
    n_fields=n_missing=start=0
    for task in truth:
        for y in task:
            x=pred[...,start:start+y.size].reshape(width+y.shape)
            start+=y.size
            assert y[-1].all() and not (y[:-1]&~y[1:]).any()
            estimate=np.where(x.any(-2),x.argmax(-2),len(y))
            actual=y.argmax(0)
            early+=(estimate<actual).sum(-1)
            late+=(estimate>actual).sum(-1)
            first+=(x[...,0,:]&~y[0]).sum(-1)
            n_fields+=y.shape[1]
            n_missing+=int((~y[0]).sum())
    assert start==pred.shape[-1] and (first<=early).all()
    out={}
    for k in range(6):
        out[ARMS[k]]=dict(early_per_order=float(early[:,k].mean()),
                          late_or_missed_per_order=float(late[:,k].mean()),
                          first_false_positive_rate=float(100.*first[:,k].mean()/n_missing))
    return dict(fields=n_fields,missing_at_first=n_missing,rates=out)


def main():
    rec=sealed(True)
    truth,_=answers(True)
    result={}
    for (m,c),(r,_,_) in rec.items():
        data=times(r["fresh"],truth[c])
        with np.load(P/f"{m}{c}.npz",allow_pickle=False) as z:
            y=z["fresh"].astype(int)
            for k in (1,2):
                change=y[:,k]-y[:,0]
                data[ARMS[k]]=[]
                for t,n in enumerate(FRESH):
                    d=change[:,t,:n]
                    data[ARMS[k]].append(dict(changed=int(np.any(d!=0,axis=0).sum()),
                                              up=int((d.sum(0)>0).sum()),down=int((d.sum(0)<0).sum()),
                                              fixed=int((d>0).sum()),lost=int((d<0).sum())))
        result[m+str(c)]=data
        if m=="N":
            print(m,c,data["fields"],data["missing_at_first"])
            for name,s in data["rates"].items():
                print(name,np.round(list(s.values()),3))
    (P/"diagnosis.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
