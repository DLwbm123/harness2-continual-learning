"""Finite two-action counterexample. No environment or language model is involved.

A learner discovers a target with probability p. If it did so, it
executes the required action with probability q. Compute the expectation
over every training group. Use this as an algebra check, not evidence
about a benchmark or the effectiveness of any optimization method.
"""
import itertools
import json
import math

def logistic(x):
    return 1/(1+math.exp(-x))

def logit(p):
    return math.log(p/(1-p))

def probabilities(params):
    p,q=map(logistic,params)
    return (1-p,p*(1-q),p*q)

def vectors(params):
    p,q=map(logistic,params)
    return ((-p,0.),(1-p,-q),(1-p,1-q))

def value(params):
    return probabilities(params)[2]

def grad(params):
    return tuple(value(params)*z for z in vectors(params)[2])

def apply(params,group,lr):
    """One ascent step. Group rewards are binary and centered and standardized."""
    p,q=map(logistic,params)
    rewards=[int(i==2) for i in group]
    c=sum(rewards)/len(group)
    if c in (0,1):return params,(1.,1.)
    weights=[lr*(x-c)/math.sqrt(c*(1-c))/len(group) for x in rewards]
    score=vectors(params)
    new=tuple(params[k]+math.fsum(a*score[i][k] for a,i in zip(weights,group)) for k in range(2))
    # Diagonal Jacobian of the step at fixed sampled group.
    jac=(1-p*(1-p)*math.fsum(weights),1-q*(1-q)*math.fsum(a for a,i in zip(weights,group) if i!=0))
    return new,jac

def evaluate(source,receiver,n=4,lr=1.0):
    """Off-diagonal entries define a fixed-data update diagnostic only."""
    probs=probabilities(source)
    score=vectors(source)
    j0=value(receiver)
    g0=grad(receiver)
    col=[0.,0.];fixed=[0.,0.]
    gain=mass=active=0.
    for group in itertools.product(range(3),repeat=n):
        w=math.prod(probs[i] for i in group)
        mass+=w
        active+=w*int(0<group.count(2)<n)
        after,jac=apply(receiver,group,lr)
        d=value(after)-j0
        gain+=w*d
        for k in range(2):
            col[k]+=w*d*math.fsum(score[i][k] for i in group)
            fixed[k]+=w*(jac[k]*grad(after)[k]-g0[k])
    assert abs(mass-1.)<1e-12
    return dict(initial=j0,coverage=active,post=j0+gain,gain=gain,d_collection=col,d_fixed=fixed)

def decompose(g00,g01,g10,g11):
    """First index samples the data, second index receives the fixed batch."""
    data=.5*((g10-g00)+(g11-g01))
    fit=.5*((g01-g00)+(g11-g10))
    assert abs(data+fit-(g11-g00))<1e-12
    return dict(total=g11-g00,collection=data,given_data=fit,interaction=g11-g10-g01+g00)

def check(donors,n=4,lr=1.0):
    a,b=[tuple(map(logit,pair)) for pair in donors]
    matrix=[evaluate(x,y,n,lr) for x in (a,b) for y in (a,b)]
    assert abs(matrix[0]['initial']-matrix[-1]['initial'])<1e-12
    assert abs(matrix[0]['coverage']-matrix[-1]['coverage'])<1e-12
    eps=1e-5; errors=[]
    for j,t in enumerate((a,b)):
        for k in range(2):
            points=[tuple(z+(s*eps if i==k else 0.) for i,z in enumerate(t)) for s in (1.,-1.)]
            hi,lo=[evaluate(x,x,n,lr)['gain'] for x in points]
            fd=(hi-lo)/(2*eps)
            errors.append(abs(fd-matrix[3*j]['d_collection'][k]-matrix[3*j]['d_fixed'][k]))
    assert max(errors)<1e-8
    return dict(choices=donors,group=n,lr=lr,matrix=matrix,
                effects=decompose(*(v['gain'] for v in matrix)),max_derivative_error=max(errors))

if __name__=='__main__':
    print(json.dumps([check([(.25,.8),(.5,.4)],n,lr) for n in (4,8) for lr in (.1,1.)],indent=2))
