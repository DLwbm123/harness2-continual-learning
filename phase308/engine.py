"""Batched multi-layer prefill hooks. The decoder remains unmodified."""
import contextlib
import math
import torch
from vllm import SamplingParams

LAYERS=(24,40,52)
SEEDS=(3101,3102,3103,3104,3105)
ARMS=('A','D','R1','R2','R3','R4','R5')
WIDTH=4
PACK=24576
HEADER=(151657,198,4913,606,788,330,453,62)

def orthogonal_banks(v):
    """v is [layer, 2, model width]. A single isometry per layer and seed."""
    assert v.shape==(3,2,5120)
    eye=torch.eye(2,dtype=torch.float64)
    vv=v.double()
    banks=[torch.zeros_like(vv),vv]
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed)
        g=torch.randn(v.shape,dtype=torch.float64,generator=gen)
        g=g-(g@vv.mT)@vv
        z=torch.linalg.qr(g.mT,mode='reduced').Q.mT
        assert (z@vv.mT).abs().max()<1e-6
        assert (z@z.mT-eye).abs().max()<1e-7
        banks.append(z)
    return torch.stack(banks).float()

def basis(rows):
    out=[]
    summary=[]
    for layer in range(len(LAYERS)):
        x=torch.cat([t[:,layer].reshape(-1,5120).double()/math.sqrt(t.shape[0]*WIDTH)
                     for t in rows if t is not None])
        g=x@x.T
        val,vec=torch.linalg.eigh(g)
        assert float(val[-2])>1e-9*float(val[-1])
        u=(vec[:,-2:].flip(1).T@x)/val[-2:].flip(0).sqrt()[:,None]
        assert (u@u.T-torch.eye(2)).abs().max()<1e-7
        out.append(u)
        summary.append((val[-2:].flip(0)/val.sum()).tolist())
    return torch.stack(out),summary

def params(n):
    return SamplingParams(temperature=0,max_tokens=n,stop=['</final>'],include_stop_str_in_output=True)

class Engine:
    def __init__(self,net):
        self.net=net
        self.layers,=net.llm.apply_model(lambda m:[m.model.layers[i] for i in LAYERS])
        assert all(l.__class__.__name__=='Qwen3DecoderLayer' for l in self.layers)
        assert net.tok.decode(list(HEADER))=='<tool_call>\n{"name": "op_'
        self.one=params(1)
        self.head=params(len(HEADER))
        self.rest=params(net.cap-len(HEADER))

    def forward(self,inputs,opts,delta=None):
        """Verify exact packing. Only touch the last four positions at each prefill."""
        lens=[len(i) for i in inputs]
        q=len(lens)
        assert sum(lens)<=PACK and q<=16 and min(lens)>WIDTH
        assert all(tuple(u[-len(HEADER):])==HEADER for u in inputs)
        expect=torch.cat([torch.arange(n,device='cuda') for n in lens])
        ends=torch.tensor(lens,device='cuda').cumsum(0)
        ids=ends[:,None]-torch.arange(WIDTH,0,-1,device='cuda')
        save=[None]*len(LAYERS)
        def hook(i):
            def pre(layer,args):
                if save[i] is not None:
                    return
                pos,h,r=args
                assert r is not None and pos.shape==expect.shape and h.shape==r.shape
                if i==0:
                    assert torch.equal(pos,expect), 'unexpected scheduling order'
                x=h[ids].float()
                if delta is None:
                    save[i]=x+r[ids].float()
                else:
                    dv=delta[:,i]
                    new=(x+dv).to(h.dtype)
                    h[ids]=new
                    actual=new.float()-x
                    save[i]=torch.stack([dv.norm(dim=-1),actual.norm(dim=-1),
                                         (actual-dv).norm(dim=-1)],-1)
            return pre
        with contextlib.ExitStack() as stack:
            for i,m in enumerate(self.layers):
                stack.callback(m.register_forward_pre_hook(hook(i)).remove)
            out=self.net.generate(inputs,'capture' if delta is None else 'act',opts)
        assert all(t is not None for t in save)
        return out,torch.stack(save,dim=1)

    def capture(self,pairs):
        """Paired B - A streams. Separate fresh KV per input."""
        values=[]
        buf=[]
        def flush():
            if buf:
                _,h=self.forward(buf,self.one)
                values.append((h[1::2]-h[::2]).cpu())
                buf.clear()
        for a,b in pairs:
            assert len(b)>len(a)
            if len(buf)+2>16 or sum(map(len,buf))+len(a)+len(b)>PACK:
                flush()
            buf.extend([a,b])
        flush()
        x=torch.cat(values)
        assert x.isfinite().all()
        return x

    def install(self,v):
        self.banks=orthogonal_banks(v).cuda()
        self.v=self.banks[1]

    def action(self,ids,diff,arms):
        coeff=torch.einsum('lwh,lkh->lwk',diff.cuda(),self.v)
        vec=torch.einsum('lwk,alkh->alwh',coeff,self.banks)
        size=vec.norm(dim=-1)
        assert torch.allclose(size[1:],size[1].expand_as(size[1:]),atol=2e-5,rtol=2e-5)
        indices=[ARMS.index(a) for a in arms]
        batch=max(1,PACK//len(ids))
        results=[]
        for k in range(0,len(indices),batch):
            group=indices[k:k+batch]
            out,z=self.forward([ids]*len(group),self.rest,vec[group])
            z=z.cpu()
            assert torch.isfinite(z).all()
            for item,stats in zip(out,z,strict=True):
                energy=stats.square().sum(dim=1)
                results.append((item,energy.double().tolist(),int((stats[:,:,1]>0).sum())))
        return results
