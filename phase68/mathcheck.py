"""Small cross-checks for the value-of-information approximation, influence and convex solve."""
import torch
from geometry import REG,influence,root,simplex,face,uncertainty,fit_short,solve,onehot


def diagnostic():
    g=torch.Generator().manual_seed(680)
    x=torch.randn((96,13),generator=g)
    x=x/x.norm(dim=1,keepdim=True)
    obs=torch.arange(len(x))%3==0
    target=torch.randint(0,77,(len(x),),generator=g)
    table=torch.arange(77)%11
    ok=table[None]==table[target,None]
    chol=root(x)
    influence_actual=influence(x,chol)
    a=x.double()
    m=a.T@a+REG*torch.eye(a.shape[1],dtype=torch.float64)
    reference=(a@torch.linalg.solve(m,a.T)).square().sum(0)
    assert float((reference-influence_actual).abs().max())<1.e-6
    w,loss=fit_short(x,ok,chol,obs,target[obs])
    q=face(x@w,ok)
    assert (q[~ok]==0).all() and (q.sum(1)-1).abs().max()<1.e-5
    assert loss[1]<loss[0]
    scores=torch.zeros(2,77)
    scores[0,[0,11]]=.5
    scores[1,[0,1]]=.5
    total,left=uncertainty(scores,table)
    assert torch.equal(total,torch.tensor([.5,.5])) and torch.equal(left,torch.tensor([.5,0.]))
    before=onehot(target)
    after=before.clone()
    after[7]=before[0]
    difference=x@(solve(x,after,chol)-solve(x,before,chol))
    effect=reference[7]*(after[7]-before[7]).square().sum()
    assert abs(float(difference.square().sum()-effect))<1.e-5
    print("conditional variance",left.tolist(),"influence error",float((reference-influence_actual).abs().max()))
    print("one row effect",float(effect),"projection loss",loss)


if __name__=="__main__":
    diagnostic()
