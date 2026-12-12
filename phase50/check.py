"""Dense algebra, token translation invariance and aligned routing on CPU."""
import torch
import math
from operators import features,BLOCKS,norm,fit,scores,batched,pack

torch.manual_seed(500)
torch.set_num_threads(1)
rows=[]
for i in range(35):
    x=torch.randn(3+i%9,16)
    g=torch.randn(len(x),8).softmax(1)
    z=features(x,g,("mass","active","rolled"))
    assert torch.allclose(z["active"],features(x+1.,g,("active",))["active"],atol=1e-6)
    assert torch.allclose(z["active"].view(8,16).sum(0),torch.zeros(16),atol=1e-6)
    if i==0:
        assert not torch.allclose(z["active"],z["rolled"])
    rows.append(dict(h=torch.randn(16),**z))
blocks=pack(rows)
scales={k:norm(b) for k,b in blocks.items()}
op=torch.arange(35)%3
for name,keys in BLOCKS.items():
    x=torch.cat([blocks[k]/scales[k] for k in keys],1).double()/math.sqrt(len(keys))
    trained=[]
    dense=[]
    for j in range(3):
        y=torch.randn(len(x))
        w=fit(blocks,scales,name,y)
        ref=x@torch.linalg.solve(x.T@x+.01*torch.eye(x.size(1),dtype=x.dtype),x.T@y.double())
        assert (scores(blocks,w)-ref).abs().max()<2.e-4
        dense.append(ref)
        trained.append(w)
    ref=torch.stack(dense)[op,torch.arange(len(x))]
    error=float((batched(blocks,pack(trained),op)-ref).abs().max())
    print(name,error)
    assert error<2.e-4
