"""Synthetic two-turn overwrite, explicit token-to-unit match, grouped numerical update."""
from experiment import Heads,prompts
from program92 import locate,units,contains,supervise,markers,span,WAYS,targets
from assess import compute,convert
from plan83 import ACTS
import torch


def check():
    line="new york, 9:30"
    words=units(line)
    assert locate(line,words,"york")==contains([4,8],words)==(1,1)
    assert locate(line,words,"new y") is None
    assert locate(line,words,"9:30")== (3,5)
    order,aligned,prior=supervise([None,(0,0)],[(0,0),(0,0)])
    assert aligned and prior and abs(order["repair"][1][(0,0)]-81/82)<1.e-8
    assert order["equal"][1][None]==.5
    d,aligned,prior=supervise([(1,1),None],[None,(2,2)])
    assert aligned and not prior and d["repair"][0]=={(1,1):1.} and d["limited"][1]=={None:1.}
    assert span(markers(6,{(1,4):1.}))==(1,4)
    cases=[dict(spec=0,turns=[("","take old"),("or?","now use new")])]
    specs=[dict(fields=[("choice","word")],service="s",intent="i")]
    items,slots,seq=prompts(cases,specs,[0])
    labels,valid,note=targets(seq,{0:[[[5,8]],[None]]},[["new"]])
    assert note["added"]==1 and len(valid)==5
    torch.set_num_threads(1)
    heads=Heads("cpu")
    x=torch.eye(2048)[:5]
    heads.fit(x,labels,valid)
    new=heads.predict(x,[1,1],slots,items,cases,specs,[0])
    prior=["dev0",0,[[[[5,8]],[[1]*len(ACTS)]],[[None],[[0]*len(ACTS)]]]]
    truth=dict(service=0,state=[[["old"]],[["new"]]],end=["new"])
    out=compute(convert(["dev0",0,new[0]],prior,cases[0],truth))
    assert out["counts"]["rescued"] and out["metrics"]["repair"]["joint"] and not out["metrics"]["first"]["joint"]
    print("checked missing proposal, two possible writes, boundary projection, update and public scoring")


if __name__=="__main__":
    check()
