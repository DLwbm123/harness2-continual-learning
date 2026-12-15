"""Sequential supervised fitting. This module never receives evaluation inputs or labels."""
from pathlib import Path
import json, math, time
import torch
from torch.nn import functional as F

RANK=8
SCALE=2.
STEPS=5
BS=32
OLD=8
RATE=0.0005
ARMS=('P','ER','F','Z','H','U','T','J','K','G')
def initial(seed):
    g=torch.Generator(device='cuda').manual_seed(seed)
    a=(torch.rand((RANK,9728),generator=g,device='cuda')*2-1)/math.sqrt(9728)
    b=torch.zeros((2560,RANK),device='cuda')
    return a,b

class Head:
    def __init__(self,file):
        q=torch.load(file,map_location='cuda',weights_only=True)
        self.eps=q['eps']
        self.w=q['w'].float()
        self.g=q['g'].float()
        self.C=(self.w[1:]-self.w[:1]).double()*self.g.double()
    def forward(self,x,h,ab):
        a,b=ab
        y=h.float()+SCALE*F.linear(F.linear(x.float(),a),b)
        return F.linear(y*torch.rsqrt(y.square().mean(-1,keepdim=True)+self.eps)*self.g,self.w)
    def row(self,ab):
        a,b=ab
        return self.C@b.double()@a.double()

class Data:
    def __init__(self,path,training):
        q=torch.load(path,map_location='cuda',weights_only=True)
        self.x,self.h=q['x'],q['h']
        self.n,self.k,self.j=q['n'],q['k'],q['j']
        assert self.n*self.j==len(self.x)
        if training:
            self.y=q['y'].reshape(-1)
            assert self.y.min()>=0 and self.y.max()<self.k
            self.oh=F.one_hot(self.y,6).float()
            self.good=(torch.arange(6,device='cuda')<self.k)
            self.flat=torch.arange(len(self.x),device='cuda').reshape(self.n,self.j)
        else:
            assert 'y' not in q
    def read(self,head,ab):
        v=head.forward(self.x,self.h,ab)[:,:self.k]
        return v.reshape(self.n,self.j,self.k)

def memory(d,idx):
    # Keep the complete document, with all seven sub-decisions if applicable.
    pos=d.flat[idx].reshape(-1)
    return (d.x[pos],d.h[pos],d.oh[pos],d.good[None,:].expand(len(pos),-1))
def bank(episodes):
    if not episodes:return None
    x,h,y,mask=[torch.cat(z) for z in zip(*episodes)]
    width=len(x)
    return x,h,y,mask,mask.float()/mask.sum(-1,keepdim=True),width

def schedule(t,d,old,seed):
    # Same current minibatches for all arms, independent of the replay draws.
    g=torch.Generator().manual_seed(830001+seed*40+t)
    cur=[index for _ in range(STEPS)for index in torch.randperm(d.n,generator=g).split(BS)]
    ids=torch.cat(cur).cuda()
    sizes=[len(x)for x in cur]
    now=d.flat[ids].reshape(-1).split([d.j*n for n in sizes])
    if not old:return list(zip(now,[None]*len(cur)))
    counts=[len(tr[0])for tr in old]
    assert all(n in (24,168) for n in counts)
    ix=torch.randint(len(old),(len(cur),OLD),generator=g)
    rand=torch.rand((len(cur),OLD),generator=g)
    def draws(s):
        cols=torch.tensor([n//24*s for n in counts])
        start=cols.cumsum(0)-cols
        return (start[ix]+(rand*cols[ix]).long()).cuda().unbind(0)
    return list(zip(now,zip(draws(24),draws(32))))

def train(head,ab,d,plan,mem,mode):
    a,b=[q.detach().clone().requires_grad_()for q in ab]
    opt=torch.optim.AdamW([a,b],lr=RATE,weight_decay=.01,foreach=False)
    for ids,draws in plan:
        opt.zero_grad(set_to_none=True)
        out=head.forward(d.x[ids],d.h[ids],(a,b))
        loss=F.cross_entropy(out[:,:d.k],d.y[ids])
        if mode!='P':
            j=draws[int(mode=='ER')]
            x,h,y,valid,uniform,_=mem
            v=head.forward(x[j],h[j],(a,b)).masked_fill(~valid[j],-1e4)
            target=uniform[j] if mode=='Z' else y[j]
            other=-(target*v.log_softmax(1)).sum(1).mean()
            loss=(1.-OLD/(OLD+BS))*loss+(OLD/(OLD+BS))*other
        loss.backward()
        torch.nn.utils.clip_grad_norm_([a,b],1.,foreach=False)
        opt.step()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return a.detach(),b.detach()

def write(head,p,f,z,scale,repair=True):
    # Small 5 x rank solve, no inversion of a full FFN weight matrix.
    h=tuple(a.double()+scale*(b.double()-c.double()) for a,b,c in zip(p,f,z))
    target=head.row(p)+scale*(head.row(f)-head.row(z))
    d=head.C@h[1]
    diff=target-d@h[0]
    shift=torch.linalg.pinv(d,rtol=1e-8)@diff
    frac=float(shift.norm()/h[0].norm().clamp_min(1e-12))
    if repair:h=(h[0]+min(1.,.5/max(frac,1e-12))*shift,h[1])
    ab=h[0].float(),h[1].float()
    return ab,dict(alpha=scale,relative=frac,pre=float(diff.norm()),
                   post=float((head.row(ab)-target).norm()),cap=bool(frac>.5 and repair))
@torch.no_grad()
def risk(head,ab,examples):
    vals=[]
    for x,h,y,m in examples:
        v=head.forward(x,h,ab).masked_fill(~m,-1e4)
        vals.append((-(y*v.log_softmax(-1)).sum(1)).mean())
    return float(torch.stack(vals).mean())
@torch.no_grad()
def select(head,p,f,z,old,current):
    # Estimate retention with unused replay probes and plasticity with current fit records.
    zero=risk(head,p,old);base=risk(head,p,[current])
    candidates=[(zero,0.,p,dict(alpha=0.,pre=0.,post=0.,cap=False))]
    trace=[]
    for s in (.125,.25,.5,1.):
        cand,meta=write(head,p,f,z,s)
        r=zero-risk(head,cand,old)
        cost=risk(head,cand,[current])-base
        trace.append([s,r,cost])
        if r>0 and cost<=.02:candidates.append((zero-r,s,cand,meta))
    _,_,state,meta=min(candidates,key=lambda q:q[:2])
    meta.update(trace=trace,base_current=base,base_old=zero)
    return state,meta

@torch.no_grad()
def restore(head,state,p,f,z,examples,current,probes,plastic,arm):
    """Recover only lost log odds on protected experiences. No test input or label."""
    anchor=p if arm=='G' else f
    def design(record,old):
        x,h,y,mask=record
        def odds(ab):
            a=head.forward(x,h,ab).masked_fill(~mask,-1e4)
            return (a*y).sum(1)-a.masked_fill(y.bool(),-1e4).logsumexp(1)
        need=(odds(state if old else p)-odds(anchor)).clamp(0.,2.)
        if old and arm!='K':
            need=torch.minimum(need,(odds(f)-odds(z)).clamp_min(0.))
        # Add a margin to the correct class, changing no competitor pair.
        target=(y[:,1:]-y[:,:1])*mask[:,1:]*need[:,None]
        a,b=anchor
        hidden=h.float()+SCALE*F.linear(F.linear(x.float(),a),b)
        rms=(hidden.square().mean(1,keepdim=True)+head.eps).sqrt()
        v=x.float()/rms
        norm=v.norm(dim=1,keepdim=True).clamp_min(1e-8)
        return v/norm,target/norm,need
    x,h,y,mask=bank(examples)[:4]
    xo,yo,no=design((x,h,y,mask),True)
    xn,yn,nn=design(current,False)
    v=torch.cat([xo,xn]).double()
    target=torch.cat([yo,yn]).double()
    gram=v@v.T
    gram.diagonal().add_(.1)
    row=torch.linalg.solve(gram,target).T@v
    a,b=anchor
    change=(torch.linalg.pinv(head.C@b.double(),rtol=1.e-8)@row)/SCALE
    frac=float(change.norm()/a.norm().clamp_min(1.e-10))
    assert math.isfinite(frac)
    change=change*min(1.,.5/max(frac,1e-12))
    before=risk(head,anchor,probes)
    new=risk(head,anchor,[plastic])
    best=(0.,0.,anchor)
    trace=[]
    for weight in (.25,.5,1.):
        q=(a.double()+weight*change).float(),b
        delta_old=risk(head,q,probes)-before
        delta_new=risk(head,q,[plastic])-new
        trace.append([weight,delta_old,delta_new])
        score=delta_old+delta_new
        if max(delta_old,delta_new)<=.02 and score<best[0]:
            best=score,weight,q
    meta=dict(alpha=best[1],trace=trace,relative=frac,cap=frac>.5,
              requested_old=float(no.mean()),requested_new=float(nn.mean()),
              positive_old=int((no>0).sum()),positive_new=int((nn>0).sum()),
              magnitude=float((best[2][0]-a).norm()/a.norm().clamp_min(1.e-10)))
    return best[2],meta

def run(train_dir,seed,save,arms=ARMS,order=tuple(range(10))):
    head=Head(train_dir/'head.pt')
    states={arm:initial(seed)for arm in arms}
    old=[];full=[];probes=[];logs=[]
    start=time.time()
    save(0,states)
    for ti,task in enumerate(order):
        d=Data(train_dir/f'train{task}.pt',True)
        plan=schedule(task,d,old,seed)
        g=torch.Generator().manual_seed(79312+task)
        eligible=torch.randperm(d.n,generator=g).cuda()
        cur=memory(d,eligible[32:96])
        partial=bank(old);allmem=bank(full)
        info={'seed':seed,'t':ti+1,'task':task,'steps':len(plan),'counts':{},'arm':{}}
        cache={}
        previous=states.copy()
        for k in arms:
            ab=previous[k]
            def fit(mode):
                key=(mode if ti else 'P',ab[0].data_ptr())
                if not ti:key=('P',0)
                if key not in cache:
                    cache[key]=train(head,ab,d,plan,allmem if mode=='ER' else partial,key[0])
                    info['counts'][key[0]]=1+info['counts'].get(key[0],0)
                return cache[key]
            if not ti or k in ('P','F','Z','ER'):
                result=fit(k)
            else:
                p,f,z=map(fit,('P','F','Z'))
                if k in ('J','K','G'):
                    plastic=memory(d,eligible[96:160])
                    result,meta=restore(head,ab,p,f,z,old,cur,probes,plastic,k)
                elif k=='T':
                    result,meta=select(head,p,f,z,probes,cur)
                else:
                    result,meta=write(head,p,f,z,1.,k!='H')
                info['arm'][k]=meta
            states[k]=result
        save(ti+1,states)
        old.append(memory(d,eligible[:24]));full.append(memory(d,eligible[:32]))
        probes.append(memory(d,eligible[24:32]))
        info['elapsed']=round(time.time()-start,2)
        print('fit',seed,ti+1,info['elapsed'],info['arm'].get('T',{}).get('alpha','-'),flush=True)
        logs.append(info)
    return states,logs
