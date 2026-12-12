"""Closed-form two-turn example and causal packing checks with no source utterances."""
from spec78 import HERE,TRAIN,ARMS,random
from clocks import distribution,risk,timeline,Write
from types import SimpleNamespace
import torch
import sys
import math
sys.path.insert(0,str(HERE))
from experiment import dispatch


class Fake:
    def __init__(self):
        self.u=torch.eye(8)[:2]
        self.b=self.u
        self.names=[]

    def forward(self,name,qs,head=None):
        self.names.append((name,len(qs)))
        if name.startswith("test_0"):
            assert all("poster" not in s for s in qs)
        m=torch.ones(len(qs),8)
        return (m,torch.zeros_like(m)),[1]*len(qs)


def test():
    torch.set_num_threads(2)
    traces=[[[0,1],[3,4]],[[2]]]
    idx,mask=timeline(traces,"cpu")
    p=torch.zeros(5)
    r=torch.zeros(5)
    r[3]=math.log(3.)
    val=distribution(p[idx],r[idx],mask)
    assert torch.allclose(val["given"][0,:2],torch.tensor([2/3,1/3],dtype=torch.float64))
    assert torch.allclose(val["asked"][0,:2],torch.tensor([1/4,3/4],dtype=torch.float64))
    assert abs(float(val["pooled"][0,0])-1/(1+math.sqrt(1.5)))<1e-8
    y,w=risk(idx,mask,val["asked"])
    assert torch.allclose(w,w.new_tensor([1,1,1,.75,.5]),rtol=0,atol=1e-8)
    assert torch.allclose(y[:,0],y.new_tensor([.25,.5,1.,1.,1.]),rtol=0,atol=1e-8)
    assert all(z[2,0]==1 and not z[2,1:].any() for z in val.values())
    job=Fake()
    common=Write(job,TRAIN)
    priv=Write(job,("early",))
    x=torch.randn(5,8)
    first=common.commit(x,idx,mask,p,r)
    snapshot=common.fit["pooled"].w.clone()
    priv.privileged(x,idx,mask,[[1,0],[0]])
    assert torch.equal(common.fit["pooled"].w,snapshot)
    catalog=[dict(fields=[["end","destination"],["start","origin"]],service="A",service_desc="A",
                  intent="B",description="route"),
             dict(fields=[["which","choice"]],service="A",service_desc="A",intent="C",description="choice")]
    cases=[dict(turns=[["","I want a ride."],["From where?","By the poster."]],spec=0),
           dict(turns=[["","The first one."]],spec=1)]*2
    a,sel,z=dispatch(job,common,priv,cases,catalog,"test",random.Random(781),False,True)
    assert all(x==0 for v in a for t in v for x in t)
    assert tuple(map(len,[sel[0]["restore"],sel[1]["random"]]))==(1,0)
    assert z[2][:3,:2].tolist()==[[0,6],[1,7],[2,0]]
    print("onset distributions, censoring, isolated supervision and turn-by-turn execution checked")


if __name__=="__main__":
    test()
