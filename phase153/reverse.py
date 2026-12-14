"""Local derivative of a frozen suffix at each individual decision, never a trainable head."""
import torch
from torch.nn import functional as F


def norm(x,w):
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1.e-6)*w


def norm_vjp(x,w,g):
    scale=torch.rsqrt(x.square().mean(-1,keepdim=True)+1.e-6)
    v=x*scale
    t=g*w
    return scale*(t-v*(t*v).mean(-1,keepdim=True))


class Trace:
    """Prefix tokens are strictly earlier. Only the last K/V depend on the edited token."""
    def __init__(self,live,i):
        self.live=live
        self.i=i
        self.rows=[]
        layer=live.root.model.layers[i]
        self.hooks=[layer.input_layernorm.register_forward_hook(self.begin),
                    layer.self_attn.attn.register_forward_pre_hook(self.context),
                    layer.post_attention_layernorm.register_forward_hook(self.middle),
                    layer.mlp.gate.register_forward_hook(self.router)]

    def begin(self,layer,args,out):
        r=self.live.runner
        n=len(r.input_batch.req_ids)
        offsets=r.query_start_loc.gpu[:n+1].long()
        self.ends=offsets[1:]-1
        self.rows.append(dict(start=out[1][self.ends].cpu(),offset=offsets.cpu()))

    def context(self,layer,args):
        q,k,v=args[:3]
        n=int(self.rows[-1]['offset'][-1])
        self.rows[-1].update(q=q[self.ends].reshape(-1,32,128).cpu(),
                             k=k[:n].reshape(-1,4,128).cpu(),
                             v=v[:n].reshape(-1,4,128).cpu())

    def middle(self,layer,args,out):
        self.rows[-1].update(mid=out[1][self.ends].cpu(),x=out[0][self.ends].cpu())

    def router(self,layer,args,out):
        z=args[0][self.ends].contiguous()
        coeff,ids,_=self.live.topk(z,out[0][self.ends].contiguous(),8,True)
        self.rows[-1].update(ids=ids.long().cpu(),coef=coeff.float().cpu())

    def close(self):
        for h in self.hooks:
            h.remove()

    def column(self,key):
        return torch.cat([r[key] for r in self.rows]).cuda()

    def backward(self,weights,d):
        get=lambda name:weights.read(self.i,name)
        x=self.column('x').float()
        ids=self.column('ids')
        p=self.column('coef')
        assert len(d)==len(x) and torch.allclose(p.sum(1),torch.ones_like(p[:,0]),atol=1.e-4)
        # Exact smooth VJP for the recorded set. Include softmax mixing, not derivatives of top-k IDs.
        score=torch.zeros_like(p)
        grad=torch.zeros_like(x)
        for e in range(128):
            r,k=torch.where(ids==e)
            if not len(r):
                continue
            name=f'mlp.experts.{e}.'
            wg,wu,wd=(get(name+q+'_proj') for q in ('gate','up','down'))
            z=d[r]@wd
            u=x[r]@wu.T
            h=x[r]@wg.T
            sig=h.sigmoid()
            score[r,k]=(z*h*sig*u).sum(-1)
            dz=z*p[r,k,None]
            grad[r]+=(dz*u*sig*(1+h*(1-sig)))@wg+(dz*h*sig)@wu
        y=p*(score-(p*score).sum(-1,keepdim=True))
        grad+=torch.bmm(y.unsqueeze(1),get('mlp.gate')[ids]).squeeze(1)
        d=d+norm_vjp(self.column('mid').float(),get('post_attention_layernorm'),grad)
        w={k:get('self_attn.'+k) for k in ('q_proj','k_proj','v_proj','o_proj','q_norm','k_norm')}
        w['norm']=get('input_layernorm')
        chunks=[]
        errors=[]
        a=0
        for r in self.rows:
            b=a+len(r['start'])
            g,err=attention_vjp(r,w,d[a:b])
            chunks.append(g)
            errors.append(err)
            a=b
        assert a==len(d)
        self.rows.clear()
        result=d+torch.cat(chunks)
        assert result.isfinite().all()
        return result,torch.stack(errors).mean(0).tolist()


def rope(z,t):
    freq=1.e7**(-torch.arange(64,device='cuda').float()/64)
    a,b=z.chunk(2,-1)
    angle=t[:,None,None]*freq
    return torch.cat([a*angle.cos()-b*angle.sin(),b*angle.cos()+a*angle.sin()],dim=-1)


def attention_vjp(r,w,d):
    off=r['offset'].cuda()
    length=off[1:]-off[:-1]
    t=length-1
    n=len(t)
    locations=torch.arange(int(length.max()),device='cuda')
    valid=locations[None,:]<length[:,None]
    pos=(off[:-1,None]+locations[None,:]).clamp_max(int(off[-1])-1)
    with torch.enable_grad():
        start=r['start'].cuda().float().requires_grad_()
        x=norm(start,w['norm'])
        q=rope(norm((x@w['q_proj'].T).reshape(n,32,128),w['q_norm']),t)
        k=rope(norm((x@w['k_proj'].T).reshape(n,4,128),w['k_norm']),t)
        v=(x@w['v_proj'].T).reshape(n,4,128)
        cq=r['q'].cuda().float()
        ck=r['k'].cuda().float()
        cv=r['v'].cuda().float()
        actual=[cq,ck[off[1:]-1],cv[off[1:]-1]]
        diffs=[((a.detach()-b).norm()/b.norm().clamp_min(1.e-9)) for a,b in zip((q,k,v),actual)]
        # The value of each variable is native. Gradients use the smooth local approximation.
        q=cq+(q-q.detach())
        last=(locations[None,:]==t[:,None])[:,:,None,None]
        K=ck[pos]+last*(k-k.detach())[:,None]
        V=cv[pos]+last*(v-v.detach())[:,None]
        att=torch.einsum('nhgd,nlhd->nhgl',q.reshape(n,4,8,128),K)/(128**.5)
        weights=att.masked_fill(~valid[:,None,None,:],-torch.inf).softmax(dim=-1)
        y=torch.einsum('nhgl,nlhd->nhgd',weights,V).reshape(n,4096)@w['o_proj'].T
        return torch.autograd.grad(y,start,d)[0].detach(),torch.stack(diffs)
