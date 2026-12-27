"""Past-only estimation of the comparative return of two proposed actions."""
from collections import defaultdict
from statistics import mean
import numpy as np

def indicators(c,cmd):
    words=c['state']['words']
    parts=cmd.lower().split()
    verb=parts[0]
    noun=parts[2] if parts[:2]==['go','to'] else (parts[1] if len(parts)>1 else '')
    prev=c['menus'][:-1]
    hist=c['history']
    assert len(prev)==len(hist)
    return [cmd in hist,any(a==cmd and m==c['menus'][-1] for a,m in zip(hist,prev)),
            noun in words,not any(cmd in m for m in prev),verb=='go',verb=='open',verb=='take']

def features(c,votes):
    u,_,k,_=c['commands']
    diff=[int(a)-int(b) for a,b in zip(indicators(c,k),indicators(c,u))]
    z=[1,sum(votes)-1]+diff
    return z+[int(bool(c['state']['held']))*x for x in z]

def fit(rows):
    scenes=defaultdict(list)
    for r in rows:scenes[r['scene']].append(r)
    if not scenes:return None
    assert len(scenes)%2==0
    parts=[]
    for s in sorted(scenes):
        x=np.array([r['x'] for r in scenes[s]],dtype='float64')
        y=np.array([r['k']-r['u'] for r in scenes[s]],dtype='float64')
        parts.append((x.T@x/len(x),x.T@y/len(x)))
    a=np.eye(len(parts[0][1]))+sum(p[0] for p in parts)
    b=sum(p[1] for p in parts)
    return np.stack([np.linalg.solve(a,b)]+[np.linalg.solve(a-m,b-v) for m,v in parts])

def predict(w,x):
    if w is None:return (0.,0.)
    scores=w@np.asarray(x,dtype='float64')
    assert np.isfinite(scores).all()
    return float(scores[0]),float(scores.min())

def decide(cases,first,second,past):
    j=cases[0]['stage']
    assert all(c['stage']==j for c in cases)
    assert sorted(set(r['stage'] for r in past))==list(range(1,j))
    assert len(cases)==len(first)==len(second)
    w=fit(past)
    initial=fit([r for r in past if r['stage']==1])
    out=[]
    for i,(c,a,b) in enumerate(zip(cases,first,second,strict=True)):
        assert a in (0,1) and b in (0,1)
        x=features(c,[a,b])
        f,lo=predict(w,x)
        _,old=predict(initial,x)
        out.append(dict(stage=j,scene=c['scene'],turn=c['turn'],index=i,x=x,
                        J=int(a+b==2),R=int(lo>1.e-10),L=int(f>1.e-10),
                        F=int(old>1.e-10),est=f,low=lo))
    return out

def paired(d,first,second):
    assert first['index']==second['index']==d['index']
    assert sorted([first['arm'],second['arm']])==[0,1]
    u,k=sorted([first,second],key=lambda obj:obj['arm'])
    t=min(u['usable'],k['usable'])
    def score(r):
        return sum(.9**z*value for z,value in enumerate(r['gain'][:t]))
    return dict(**d,u=score(u),k=score(k),valid=t,cut=int(t<3),
                call=first['call']+second['call'],tokens=first['tokens']+second['tokens'])
