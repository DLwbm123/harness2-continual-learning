"""KL projection onto a common expected-gain constraint. No model dependency."""
import math

def mix(logp,delta):
    assert delta>=0 and logp<=1.e-10
    a=min(0.,logp)
    # log Z = log((1-p)+p exp(delta)); use expm1 near a=0.
    x=a+delta
    high=max(0.,x)
    logz=high+math.log((-math.expm1(a))*math.exp(-high)+math.exp(x-high))
    return max(0.,-math.expm1(-logz))

def project(logp,benefits,weighted=True):
    assert len(logp)==len(benefits)>0
    assert all(math.isfinite(z)and z<=1.e-10 for z in logp)
    assert all(math.isfinite(v) and v>0 for v in benefits)
    capacity=[-math.expm1(min(0.,p))*v for p,v in zip(logp,benefits,strict=True)]
    limit=math.fsum(capacity)
    def trial(g):
        ws=[mix(s,g*d if weighted else g)for s,d in zip(logp,benefits,strict=True)]
        gain=math.fsum(x*y for x,y in zip(capacity,ws,strict=True))
        return gain,ws
    target=.5*limit;lo=0.;hi=1.
    while trial(hi)[0]<target:
        hi*=2
        if hi>1.e6:raise FloatingPointError('gain dual out of range')
    for _ in range(70):
        mid=(lo+hi)/2.
        if trial(mid)[0]<target:lo=mid
        else:hi=mid
    gain,mix_weights=trial(hi)
    assert math.isclose(gain,target,rel_tol=1.e-9,abs_tol=1.e-10)
    return dict(dual=hi,possible=limit,expected=gain,weights=mix_weights)
