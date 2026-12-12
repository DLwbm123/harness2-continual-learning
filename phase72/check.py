"""Single-step causality and agreement of batched and sequential log evidence."""
from evidence import find,histories,logbase,test,counts
from scopes import Loop,support
import math
import torch
import torch.nn.functional as F


def verify():
    torch.manual_seed(72)
    prior=torch.tensor([[0,1,2],[1,2,3]])
    h=torch.stack([counts(x)*200 for x in prior])
    ids=torch.tensor(([0,1,2]*20)+([44,45,50]*5))
    route,best=find(ids,h)
    assert route[31]==0 and route[-1]==-1
    for i in range(len(ids)):
        z=ids[max(0,i+1-32):i+1]
        x=[.5]*77
        lp=0.
        for j,v in enumerate(z.tolist()):
            lp+=math.log(x[v]/(38.5+j))
            x[v]+=1
        assert abs(lp-float(logbase(counts(z))))<1.e-10
        assert route[i]==find(z,h)[0][-1]
    learner=Loop()
    def block(raw):
        x=F.normalize(torch.randn(len(raw),16))
        v=torch.randn(len(raw),77)
        v.scatter_(1,raw[:,None],10.)
        return x,v,raw
    def commit(state,values):
        m=support([i//7 for i in values[2].tolist()],[i//7 for i in range(77)],"cpu")
        return state.after(*values,m)
    assert commit(learner,block(ids[:60]))["room"]==0
    assert commit(learner,block(ids[60:]))["room"]==1
    sample=block(ids)
    a=learner.before(*sample)
    b=learner.before(*(i[:47] for i in sample))
    assert torch.equal(a[:47],b)
    assert commit(learner,block(ids[:60]))["room"]==0
    print("fixed sequence, incremental evidence and prefix predictions agree")


if __name__=="__main__":
    verify()
