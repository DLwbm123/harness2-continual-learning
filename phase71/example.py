"""Hand-worked interval, local replies and state carry. No access to the corpus or GPU."""
from layout import queries,DEPLOY
import sys
from layout import HERE
from measure import inspect,conflict
sys.path.insert(0,str(HERE))
from experiment import decisions
from intervals import targets
import torch


def check():
    specs=[dict(fields=[["start","starting point"],["end","end point"]],
            service="Ride",service_desc="Ride service",intent="Route",description="Estimate route")]
    cases=[dict(spec=0,turns=[["","Take me to the station."],
                              ["Where are you?","At the library."]])]
    prompts,spans=queries(cases,specs,True)
    assert all("library" not in s for s in prompts[:2])
    # First field is requested after the first utterance. Second is never requested.
    f=torch.zeros(4)
    d,info=targets(spans,[[1,0]],f,f)
    assert info["keys"]==2 and info["certain"]==1
    target,w=d["interval"]
    assert torch.allclose(w,torch.tensor([1.,1.,1.,1/3],dtype=w.dtype))
    assert torch.allclose(target,torch.tensor([0.,2/3,1.,1.],dtype=w.dtype))
    # First reply establishes destination. Next reply establishes origin only.
    pre=decisions(spans,{a:[1,0,0,1] for a in DEPLOY})[0]
    row=dict(answers=[pre],truth=[2,3],n=2,service=0,fresh=True,last=[1,0])
    out=inspect([row])[0]
    assert out["interval"]["all"] and not out["reset"]["all"]
    assert conflict([row])["first_outside"]==0
    # A simultaneous request at the call is left untrained in all branches.
    m,info=targets(spans,[[2,0]],f,f)
    assert info["skipped"]==1 and all(not v[1][::2].any() for v in m.values())
    print("local context, onset probabilities, weighting, carry, censoring verified")


if __name__=="__main__":
    check()
