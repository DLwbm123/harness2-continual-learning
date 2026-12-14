"""Native, full-depth interventions using only the active rank-four parameters."""
from pathlib import Path
import sys
import numpy as np
import torch
from native import new_model,Weights,Middle,cleanup
from adapter import ExpertDelta


class Runner:
    def __init__(self):
        self.live=new_model()
        w=Weights()
        self.mid=Middle(self.live,w)
        w.close()
        self.module=ExpertDelta(rank=4).cuda()
        self.module.requires_grad_(False)

    @torch.no_grad()
    def apply(self,level,ids,state,texts,features=False):
        self.mid.clear()
        mounted=None
        if state is not None:
            a,b=state
            assert a.shape==(1,8,4,768) and b.shape==(1,8,2048,4)
            self.module.a.zero_()
            self.module.b.zero_()
            self.module.a[ids]=a[0]
            self.module.b[ids]=b[0]
            if level==23:
                self.mid.delta=self.module
            else:
                assert level==47
                mounted=self.module
        try:
            f,z,_=self.live.collect(texts,mounted,progress=10000000)
            assert z.isfinite().all()
            if features:
                assert state is None
                return f,z
            return (z[:,0]-z[:,1]).cpu().numpy(),f[2].cpu().numpy()
        finally:
            self.mid.clear()
            self.mid.delta=None

    def close(self):
        self.mid.close()
        cleanup()


def proposal_scores(z,probes,metrics):
    vals=np.split(z,np.cumsum([len(a) for a,p in probes])[:-1],1)
    loss=np.stack([metrics(x,p)[:,:2] for x,(_,p) in zip(vals,probes)])
    benefit=loss[:,0]-loss[:,1]
    gain=np.stack([benefit[:-2].mean(0),benefit[-2:].mean(0)])
    b,h=gain.T
    ok=(h.min()>=-1.e-10 and h.max()>1.e-10) or (
        np.abs(h).max()<=1.e-10 and b.min()>=-1.e-10 and b.max()>1.e-8)
    return int(ok),gain
