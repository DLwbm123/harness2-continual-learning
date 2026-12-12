"""Changing unavailable long views must not alter the selected-policy trajectory.
This also exercises the fact that the all-access control can change simultaneously."""
from acquire import Cycle,Archive
from catalog import plans
import torch
import torch.nn.functional as F
import copy


def check():
    torch.set_num_threads(1)
    g=torch.Generator().manual_seed(912)
    n,d=180,12
    archive=object.__new__(Archive)
    archive.short=F.normalize(torch.randn((n,d),generator=g))
    z=torch.randn((n,77),generator=g)
    archive._long=dict(x=F.normalize(torch.randn((n,d),generator=g)),v=z,y=z.argmax(1))
    stream=plans(680,3)
    ids=[torch.arange(60*t,60*(t+1)) for t in range(3)]
    receipts=[torch.randint(0,11,(60,),generator=g).tolist() for t in range(3)]
    def play(src):
        cycle=Cycle("cpu",680)
        cycle.x=src.short[:0]
        out=[]
        for t,i in enumerate(ids):
            out.append(cycle.request(src,t,i,stream[t]))
            cycle.consolidate(t,receipts[t],stream[t])
        return cycle.views,torch.cat(out)
    initial,reference=play(archive)
    changed=copy.deepcopy(archive)
    other=~initial["projected"].observed
    changed._long["x"][other]=F.normalize(torch.randn((int(other.sum()),d),generator=g))
    changed._long["v"][other]*=-1
    changed._long["y"]=changed._long["v"].argmax(1)
    second,outputs=play(changed)
    assert not torch.equal(second["all"].teacher,initial["all"].teacher)
    for k in ("projected","hard","anchor","fixed"):
        before,after=initial[k],second[k]
        assert torch.equal(before.observed,after.observed) and torch.equal(before.labels,after.labels)
        assert torch.equal(before.teacher,after.teacher) and torch.equal(before.w,after.w)
    from scheme import ARMS
    assert torch.equal(outputs[:,ARMS.index("projected")],reference[:,ARMS.index("projected")])
    print("unchanged limited-access policy with altered long views",int(other.sum()))


if __name__=="__main__":
    check()
