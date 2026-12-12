"""An additive low-rank branch inside the last sparse feed-forward block."""
import math
import torch
from torch import nn
import torch.nn.functional as F


class ExpertDelta(nn.Module):
    def __init__(self, rank=4):
        super().__init__()
        self.a = nn.Parameter(torch.randn(128,rank,768)/math.sqrt(768))
        self.b = nn.Parameter(torch.zeros(128,2048,rank))

    def forward(self, ids, weighted_inputs):
        a,b = self.a[ids],self.b[ids]
        small = torch.matmul(a,weighted_inputs.float().unsqueeze(-1))
        return torch.matmul(b,small).squeeze(-1).sum(1)


def logits(features, head, adapter=None):
    main,skip,ids,inputs = features
    norm,rows = head
    if adapter is not None:
        main = (main.float()+adapter(ids,inputs)).to(main.dtype)
    y = main.float()+skip.float()
    y = y*torch.rsqrt(y.square().mean(-1,keepdim=True)+1e-6)
    normalized = (y.to(norm.dtype)*norm)
    return F.linear(normalized.float(),rows.float())


def select(features, indices):
    return tuple(t[indices] for t in features)


def join(batches):
    return tuple(torch.cat(v) for v in zip(*batches))
