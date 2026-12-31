"""Numerical checks of the two targets and their factorized cross-entropy."""
import math
from target import project,mix

def test_targets():
    x=[-1.e-12,-.03,-.9,-5.,-8.,-1100.]
    g=[.5,1.,2.,.5,1.,1.]
    plans=[project(x,g,k)for k in (False,True)]
    assert abs(plans[0]['expected']-plans[1]['expected'])<1.e-10
    assert max(abs(i-j)for i,j in zip(plans[0]['weights'],plans[1]['weights'],strict=True))>.01
    assert abs(mix(-.4,0))<1.e-12 and mix(-700.,1400.)==1.
    for a,j in zip((False,True),plans,strict=True):
        recover=0.
        for s,d,w in zip(x,g,j['weights'],strict=True):
            p=math.exp(s)
            t=s+j['dual']*(d if a else 1.)
            q=1./(1.+(-math.expm1(s))*math.exp(-t)) if t>-700 else 0.
            assert abs(p+(1.-p)*w-q)<1.e-12
            recover+=d*(q-p)
        assert abs(recover-.5*sum(d*(1.-math.exp(s))for d,s in zip(g,x,strict=True)))<1.e-10
    tie=project(x,[1.]*len(x),True)
    assert tie==project(x,[1.]*len(x),False)

def test_chain():
    import torch
    from loss import path_loss
    torch.manual_seed(355)
    def joint(parts):
        pass_log=0.;logprobs=[]
        for v in parts:
            logprobs.extend(pass_log+x for x in v[1:])
            pass_log=pass_log+v[0]
        return torch.stack(logprobs+[pass_log])
    for w in (0.,.1,.5,1.):
        sizes=[3,4,2,9]
        ref=[torch.randn(n,dtype=torch.float64).log_softmax(0)for n in sizes]
        raw=[torch.randn(n,dtype=torch.float64,requires_grad=True)for n in sizes]
        curr=[v.log_softmax(0)for v in raw]
        target=(1.-w)*joint(ref).exp();target[-1]+=w
        assert abs(float(target.sum())-1.)<1.e-12
        expected=-(target*joint(curr)).sum()
        val=path_loss(curr,ref,w)
        assert abs(float((val-expected).detach()))<1.e-10
        left=torch.autograd.grad(val,raw,retain_graph=True)
        right=torch.autograd.grad(expected,raw)
        assert max(float((l-r).abs().max())for l,r in zip(left,right,strict=True))<1.e-10

if __name__=='__main__':
    test_targets();test_chain();print('projection and chain rule checked')
