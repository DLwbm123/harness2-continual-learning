"""Check evidence against unbalanced writes and cross-check the learner and numeric audit."""
from plan91 import widen,scope,K,ARMS,WAYS
from admission import Renew
from assess import validate
from types import SimpleNamespace
from collections import Counter,defaultdict
import torch


def check():
    bulk=[1]*K
    concentrated=bulk.copy()
    concentrated[133]=30
    q=widen([4],[concentrated,bulk])
    assert q["renew"]==[4] and q["once"]==[4,133]
    assert widen([4],[concentrated]*2)["renew"]==[4,133]
    torch.manual_seed(910)
    torch.set_num_threads(1)
    h=torch.eye(K)
    model=SimpleNamespace(norm=SimpleNamespace(forward=lambda a,b:(a+b,b)),head=(None,h),options=list(range(K)))
    fake=SimpleNamespace(u=h,b=h,model=model)
    learner=Renew()
    stored=defaultdict(list)
    releases=defaultdict(Counter)
    for t in range(4):
        z=torch.arange(180)%6
        state=h[z]+torch.randn(180,K)*.01
        d=dict(x=torch.nn.functional.normalize(state),v=state,y=z,main=state,skip=torch.zeros_like(state))
        out,flag,layer=learner.before(fake,d)
        assert out.shape==(len(z),len(ARMS)) and flag.shape==(len(z),2)
        if layer is not None:
            read=(state+layer(None,None,state)).argmax(1)
            assert torch.equal(read,out[:,-1])
        table=torch.randperm(K)//15
        dest,note=learner.after(d,table[None]==table[z,None])
        validate(note,[r.h.tolist() for r in learner.original.rooms],stored,releases)
    assert max(map(len,stored.values()))==4
    print("checked one-sided counts, changing tables, revisions, readout and four writes")


if __name__=="__main__":
    check()
