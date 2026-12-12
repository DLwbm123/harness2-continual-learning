"""Posterior over hold and quote writes from delayed, possibly unaligned tool feedback."""
from plan83 import TRAIN
from collections import Counter
from math import exp,isclose


def distribution(logits):
    raw=[1.]+[exp(max(-8.,min(8.,z))) for z in logits]
    den=sum(raw)
    return [v/den for v in raw]


def posterior(priors,hits):
    # m denotes the probability that the held value is already a final-value match.
    assert any(any(h) for h in hits)
    m=0.
    prefix=[]
    for p,h in zip(priors,hits,strict=True):
        prefix.append(m)
        m=p[0]*m+sum(u for u,good in zip(p[1:],h,strict=True) if good)
    assert m>0.
    # b[0], b[1] are the probability of success downstream if we leave the turn in either state.
    b=(0.,1.)
    reverse=[]
    for p,h,w in reversed(list(zip(priors,hits,prefix,strict=True))):
        keep=p[0]*((1.-w)*b[0]+w*b[1])
        write=[u*b[int(good)] for u,good in zip(p[1:],h,strict=True)]
        total=keep+sum(write)
        assert total>0 and isclose(total,m,rel_tol=1.e-7,abs_tol=1.e-25)
        reverse.append([v/total for v in (keep,*write)])
        b=tuple(p[0]*a+sum(write) for a in b)
    return reverse[::-1]


def targets(traces,feedback,gaps):
    # Each row consists of a field's consecutive turns. Indices are ordered by turn and then case.
    size=len(gaps)
    dst={key:[None]*size for key in TRAIN}
    stats=Counter()
    for fields,call in zip(traces,feedback,strict=True):
        for seq,want in zip(fields,call,strict=True):
            stats["fields"]+=1
            flags=[[value==want for value,_ in turn] for turn in seq]
            matches=sum(map(sum,flags))
            stats["anchors"]+=int(matches>0)
            stats["multiple"]+=int(matches>1)
            p=[distribution([gaps[i] for _,i in turn]) for turn in seq]
            if matches:
                point=[[float(not any(h)),*map(float,h)] for h in flags]
                cond=posterior(p,flags)
            else:
                point=cond=p
            for name,probs in (("imitate",p),("point",point),("anchored",cond),("condition",cond)):
                for turn,q in zip(seq,probs,strict=True):
                    assert isclose(sum(q),1.,abs_tol=1.e-8)
                    for (_,i),v in zip(turn,q[1:],strict=True):
                        mass=q[0]+v
                        if name=="anchored" and not matches:
                            mass=0.
                        assert dst[name][i] is None
                        dst[name][i]=(v/mass if mass else 0.,mass)
    assert all(all(a is not None for a in out) for out in dst.values())
    return dst,dict(stats)
