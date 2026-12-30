"""Recomputing an exact one-option selector can change closed-loop value discontinuously."""
import math
def example(h=.001):
    now=.5
    finish=.6
    p=now/finish+h
    q=now/finish-h
    def value(x,unchanged=False):
        # At the second decision the option finishes for sure.
        return x if unchanged or x*finish>now else now
    d=p*math.log(p/q)+(1-p)*math.log((1-p)/(1-q))
    bound=(1+p)*math.sqrt(d/2)
    fixed=value(p)-value(q,True)
    switched=value(p)-value(q)
    assert fixed<=bound<switched
    return dict(p=p,q=q,before=p*finish,after=q*finish,delta=d,
                N=1+p,bound=bound,fixed=fixed,reselect=switched,
                switch_term=value(q,True)-value(q))

if __name__=='__main__':
    for d in (.01,.001,.0001):
        print(example(d))
