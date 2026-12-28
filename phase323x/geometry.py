"""Project a difference between two actual parameter steps, not their raw training gradients."""
import torch

def project(delta,gradients,radius):
    # With two nonzero constraints the minimizer lies on zero, one, or two faces.
    assert delta.ndim==1 and len(gradients)==2 and float(radius)>=0
    d=delta.double()
    assert torch.isfinite(d).all()
    eps=1.e-10*max(1.,float(d.norm()))
    unit=[]
    for g in gradients:
        g=g.double()
        assert g.shape==d.shape and torch.isfinite(g).all()
        if float(g.norm())>0:unit.append(g/g.norm())
    opts=[d,torch.zeros_like(d)]
    opts.extend(d-g*torch.dot(d,g) for g in unit)
    if len(unit)==2:
        a,b=unit
        b_perp=b-torch.dot(a,b)*a
        if float(b_perp.norm())>1.e-10:
            b_perp=b_perp/b_perp.norm()
            opts.append(d-a*torch.dot(d,a)-b_perp*torch.dot(d,b_perp))
    feasible=[z for z in opts if all(float(torch.dot(g,z))<=eps for g in unit)]
    result=min(feasible,key=lambda u:float((u-d).norm()))
    # A cone is invariant under positive rescaling. Project radially after finding its closest point.
    n=float(result.norm())
    u=result*min(1.,float(radius)/n) if n else result
    m=float(d.norm())
    control=d*(float(u.norm())/m) if m else d
    assert abs(float(control.norm()-u.norm()))<=eps and float(u.norm())<=float(radius)+eps
    assert all(float(torch.dot(u,g))<=eps for g in unit)
    return u,control

def validate():
    z=torch.zeros(3,dtype=torch.float64)
    x,y,e=torch.eye(3,dtype=torch.float64)
    for d,g,r,w in (
        (x+y,[x,y],4,z),(-x-y,[x,y],4,-x-y),(x-y,[x,y],4,-y),
        (2*x+y+e,[x,x+y],.25,.25*e),(3*x+2*y,[x,-x],1,y),
        (y,[x,x],0,z),(z,[x,y],1,z),(x+e,[z,z],2,x+e)):
        a,b=project(d,g,r)
        assert torch.allclose(a,w) and abs(float(a.norm()-b.norm()))<1.e-8
    # First-order optimality against an independently constructed feasible sample.
    torch.manual_seed(32371)
    for _ in range(48):
        d,a,b=torch.randn(3,8,dtype=torch.float64)
        p,n=project(d,[a,b],1.)
        draw=torch.randn(200,8,dtype=torch.float64)
        draw=draw/draw.norm(dim=1,keepdim=True)
        valid=draw[(draw@a<=0)&(draw@b<=0)]
        if len(valid):assert float(((valid-p)@(d-p)).max())<=1.e-8
    print('analytic and variational checks passed')

if __name__=='__main__':validate()
