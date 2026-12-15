"""Use the very same fused BF16 residual + normalization for new-task replay."""
import sys
import torch
from torch.nn import functional as F


def fused(main,skip,head):
    original=sys.executable
    try:
        sys.executable='python'
        from vllm import _custom_ops as ops
    finally:
        sys.executable=original
    y=main.to(dtype=torch.bfloat16,copy=True,memory_format=torch.contiguous_format)
    h=skip.to(dtype=torch.bfloat16,copy=True,memory_format=torch.contiguous_format)
    assert y.ndim==2 and y.shape==h.shape and head[0].dtype==y.dtype
    ops.fused_add_rms_norm(y,h,head[0],1.e-6)
    return F.linear(y.float(),head[1].float())


def logits(f,head,module=None):
    main,skip,ids,inputs=f
    if module is not None:
        main=main.float()+module(ids,inputs)
    return fused(main,skip,head)


def score(cache,state,idx):
    x,m,h=cache.batch(idx)
    a,b=state
    low=torch.einsum('eni,beri->bner',x,a)
    change=torch.bmm(low.flatten(2),b.transpose(2,3).flatten(1,2))
    y=change+m
    z=fused(y.flatten(0,1),h.expand_as(y).flatten(0,1),(cache.norm,cache.head))
    return (z[:,0]-z[:,1]).view(len(a),-1).double()


def replay(cache,idx):
    z=fused(cache.main[idx],cache.skip[idx],(cache.norm,cache.head))
    assert torch.isfinite(z).all()
    return (z[:,0]>z[:,1]).cpu().numpy()
