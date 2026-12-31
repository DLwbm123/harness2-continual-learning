"""Conditional likelihood check on a tiny deterministic example. No model weights required."""
import torch
import torch.nn.functional as F
import math
from measure import target

class Tiny:
    def __init__(self):
        self.w=torch.randn(8,8,dtype=torch.float64,requires_grad=True)
    def hidden(self,row,key):
        return self.w[[row[key][-1],*row['y'][:-1]]]
    def logp(self,x):
        return F.log_softmax(x/.85,dim=-1)

def test(objective,score):
    torch.manual_seed(35445)
    torch.set_num_threads(1)
    model=Tiny()
    a=dict(p=[1],commands=[[2,3,4],[2,3,6,7]],verified=-1.,logged=1.)
    ref=[float(score(model,a['p'],u).detach())for u in a['commands']]
    for k in ('D','P','C'):
        loss,n=objective(model,k,a,ref)
        grad=torch.autograd.grad(loss,model.w)[0]
        assert torch.isfinite(grad).all()
        delta=(grad[3,4]-grad[3,6]).item()
        if k in ('D','P'):
            assert n==7 and abs(float(loss.detach())-math.log(2))<1.e-9
            assert grad[[1,2]].abs().max().item()<1.e-10
            assert abs(delta-(-.5 if k=='D'else .5)/.85)<1.e-9
        else:
            assert n==4 and delta>0
    print('same prefix cancels, preference reversal and command direction checked')

if __name__=='__main__':
    from loss import objective,score
    test(objective,score)
