"""Statistics of frozen representations with row-weighted local output edits."""
import torch


class Moments:
    def __init__(self,n,k,device,decay=1.):
        self.gram=torch.zeros((n,n),dtype=torch.float64,device=device)
        self.target=torch.zeros((n,k),dtype=torch.float64,device=device)
        self.w=torch.zeros((n,k),dtype=torch.float32,device=device)
        self.decay=decay

    def add(self,x,y,weight=None):
        xd=x.double()
        xt=xd.T if weight is None else xd.T*weight.double()[None]
        self.gram.mul_(self.decay).addmm_(xt,xd)
        self.target.mul_(self.decay).addmm_(xt,y.double())

    def fit(self,reg=.01):
        g=self.gram.clone()
        g.diagonal().add_(reg)
        self.w=torch.cholesky_solve(self.target,torch.linalg.cholesky(g)).float()
        assert self.w.isfinite().all()
        return self.w

    def size(self):
        return sum(x.numel()*x.element_size() for x in (self.w,self.gram,self.target))
