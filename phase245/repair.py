"""Closed form repair at the direct-teaching state. All targets are reflective estimates."""
import torch
from torch.nn import functional as F
import factors as f

def risk(head,s,x,y):
    return float(F.binary_cross_entropy_with_logits(f.score(x,s,head),y))

@torch.no_grad()
def restore(head,c,first,p,d,z,prior,cur,constrain):
    old,yold,used=prior
    new,ynew,seen=cur
    keep=torch.ones(len(yold),dtype=torch.bool,device=yold.device)
    keep[used]=False
    if len(used)==0 or not keep.any() or len(seen)<2:
        return d,dict(alpha=0.,reason='insufficient training support')
    def request(table,y,reference,isold):
        sign=(y>.5).float()*2.-1.
        now=f.score(table,d,head)
        aim=torch.minimum(sign*f.score(table,reference,head),torch.logit(y).abs())
        need=(aim-sign*now).clamp(0.,2.)
        if constrain and isold:
            need=torch.minimum(need,((now-f.score(table,z,head))*sign).clamp_min(0.))
        x,base,skip=table
        hidden=base.float()+skip.float()+f.transform(x,d)
        rms=(hidden.square().mean(-1,keepdim=True)+1e-6).sqrt()
        v=x.flatten(1)/rms
        lens=v.norm(dim=1,keepdim=True)
        effective=lens.flatten()>1.e-9
        v=v[effective]/lens[effective]
        y=(need*sign)[effective,None]/lens[effective]
        return v,y,int((need[effective]>0).sum())
    a,b=d
    vo,yo,no=request(f.subset(old,used),yold[used],first,True)
    vn,yn,nn=request(f.subset(new,seen[::2]),ynew[seen[::2]],p,False)
    v=torch.cat((vo,vn)).double()
    targets=torch.cat((yo,yn)).double()
    if not len(v):return d,dict(alpha=0.,reason='no routed support')
    kernel=v@v.T
    kernel.diagonal().add_(.1)
    row=(torch.linalg.solve(kernel,targets).T@v).reshape(8,-1)
    axis=torch.einsum('h,ehr->er',c,b.double())
    shift=axis[:,:,None]*row[:,None,:]/axis.square().sum(1).clamp_min(1.e-18)[:,None,None]
    ratio=shift.norm(dim=(1,2))/a.norm(dim=(1,2)).clamp_min(1.e-10)
    shift=shift*(.5/ratio.clamp_min(1.e-18)).clamp_max(1.)[:,None,None]
    def check(q):
        return (risk(head,q,f.subset(old,keep),yold[keep]),
                risk(head,q,f.subset(new,seen[1::2]),ynew[seen[1::2]]))
    old0,current0=check(d)
    best=(0.,0.,d)
    trace=[]
    for alpha in (.25,.5,1.):
        candidate=(a.double()+alpha*shift).float(),b
        r,t=check(candidate)
        dr,dt=r-old0,t-current0
        trace.append([alpha,dr,dt])
        if max(dr,dt)<=.02 and dr+dt<best[0]:
            best=dr+dt,alpha,candidate
    info=dict(alpha=best[1],trace=trace,limited=int((ratio>.5).sum()),constrain=constrain,
              old_positions=len(used),probes=int(keep.sum()),positive_old=no,positive_new=nn)
    return best[2],info
