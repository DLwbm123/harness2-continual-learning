"""One causal prefill point. No shared prefix blocks across requests."""
import torch
from vllm import SamplingParams

class Probe:
    def __init__(self,net):
        self.net=net
        layer,=net.llm.apply_model(lambda model: model.model.layers[40])
        assert layer.__class__.__name__=='Qwen3DecoderLayer'
        self.layer=layer

    def execute(self,ids,delta,cap):
        # Pack only copies of one prompt. vLLM's uniprocess eager path
        # schedules equally long fresh requests together in admission order.
        n, q=len(ids),len(delta)
        assert 0<q<=5 and (q==1 or q*n<=4096) and n>1 and cap>=1
        saved=[]
        def before(module,args):
            if saved:
                return
            pos,h,r=args
            assert r is not None and pos.ndim==1 and h.shape==r.shape
            if q==1 and int(pos[-1])<n-1:
                return
            if q>1:
                assert pos.numel()==q*n
                assert torch.equal(pos,torch.arange(n,device=pos.device,dtype=pos.dtype).repeat(q))
            else:
                assert int(pos[-1])==n-1
            idx=torch.arange(q,device=h.device)*n+(n-1) if q>1 else [len(pos)-1]
            x=h[idx].float()
            total=x+r[idx].float()
            assert total.shape==(q,5120)
            # The layer fuses h+r into input_layernorm. Edit the MLP term only.
            if delta[0] is not None:
                change=torch.stack(delta).to(x.device)
                target=(x+change).to(h.dtype)
                h[idx]=target
                realized=target.float()-x
                assert torch.isfinite(realized).all()
                saved.append((total.cpu(),realized.norm(dim=1).cpu().tolist(),
                              (realized-change).norm(dim=1).cpu().tolist()))
            else:
                assert q==1
                saved.append((total.cpu(),[0.],[0.]))
        handle=self.layer.register_forward_pre_hook(before)
        try:
            params=SamplingParams(temperature=0,max_tokens=cap,stop=['</final>'],
                                  include_stop_str_in_output=True)
            out=self.net.generate([ids]*q,'prefill',params)
        finally:
            handle.remove()
        assert len(saved)==1
        return (out,*saved[0])

    def capture(self,ids):
        out,h,_,_=self.execute(ids,[None],1)
        assert len(out[0].token_ids)==1 and torch.isfinite(h).all()
        return h[0],int(out[0].token_ids[0])

    def redirect(self,ids,vecs,cap,ref):
        size=max(1,4096//len(ids))
        result=[]
        for j in range(0,len(vecs),size):
            chunk=vecs[j:j+size]
            out,h,actual,errs=self.execute(ids,chunk,cap)
            residual=(h-ref.unsqueeze(0)).norm(dim=1)/ref.norm().clamp_min(1e-6)
            assert residual.max()<0.03, 'mismatched residual stream'
            for i,r in enumerate(out):
                expected=float(chunk[i].norm())
                if expected==0:
                    assert actual[i]==0
                result.append((r,dict(requested=expected,applied=actual[i],
                                     error=errs[i],drift=float(residual[i]))))
        return result
