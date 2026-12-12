"""Check reference intervention response, receipt visibility, and view isolation without data."""
from learner import Loop,Access
from counterfactual import program,normal,reduce_by_version,target
from catalog import plans
from setup74 import SEEDS,ARMS,POLICIES
import torch
import torch.nn.functional as F
from copy import deepcopy


def verify_changes():
    x,z=[F.normalize(torch.randn(n,12,dtype=torch.float64)) for n in (30,70)]
    first=torch.arange(len(x))%6
    second=(first+1)%6
    phases=torch.arange(len(z))%2
    tables=torch.tensor([[0,0,1,1,2,2],[0,2,2,1,1,0]])
    observed=torch.randint(0,3,(len(z),))
    rows,weights,log=program(x,z,first,second,phases,tables,observed,6,3,740)
    for name,v in weights.items():
        p=target(first,second,rows,v,6)
        actual=z@torch.linalg.solve(x.T@x+torch.eye(x.shape[1],dtype=x.dtype)*.01,x.T@p)
        err=torch.zeros(len(z),3,dtype=x.dtype).scatter_add_(1,tables[phases],actual)
        sq=(err-F.one_hot(observed,3)).square().sum()
        assert abs(float(sq)-log["costs"][name])<1.e-9
    # All proposed moves are within a group of every remaining table.
    a=2*(first//2)
    _,w,info=program(x,z,a,a+1,phases*0,tables,observed,6,3,740)
    assert info["invisible"]==len(a) and not w["joint"].any()
    print("refitted costs verified, all indistinguishable edits retained their prior labels")


def visibility():
    store=object.__new__(Access)
    n=240
    store.short=F.normalize(torch.randn(n,12))
    v=torch.randn(n,77)
    store._long=dict(x=F.normalize(torch.randn(n,12)),v=v,y=v.argmax(1))
    batches=plans(1740,3)
    y=torch.randint(0,77,(n,))
    def run(dataset):
        learner=Loop(740,"cpu")
        rows=[]
        logs=[]
        for t,b in enumerate(batches):
            ids=torch.arange(80*t,80*(t+1))
            rows.append(learner.before(t,ids,dataset))
            logs.append(learner.after(t,dict(table=b,receipts=torch.tensor(b)[y[ids]].tolist())))
        return torch.cat(rows),learner,logs
    real,old,trace=run(store)
    hidden=(real[:,0]&(1<<ARMS.index("joint")))==0
    assert hidden.sum()==128
    another=deepcopy(store)
    for val in another._long.values():
        val[hidden]=0
    fake,new,other=run(another)
    assert torch.equal(real[:,ARMS.index("joint")+1],fake[:,ARMS.index("joint")+1]) and trace==other
    assert all(torch.equal(a,b) for a,b in zip(old.weights["joint"],new.weights["joint"],strict=True))
    print("withheld long views changed",int(hidden.sum()),"of",n,"with identical main decisions and updates")


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(740)
    verify_changes()
    visibility()
