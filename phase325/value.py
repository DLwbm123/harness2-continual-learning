"""A continuation forecast fitted to earlier, unprompted ordinary actions only."""
from collections import defaultdict,Counter
from math import fsum,isfinite
from statistics import mean
from select_action import initial,apply,opportunity
from observations import parse
from split import room

def describe(state,menu,action,earlier):
    if menu is None:return None
    possible=sorted({a.split()[0] for a in menu if apply(state,a)['value']>state['value']})
    return [int(bool(possible)),int(state['held'] is not None),int(action in earlier),
            action.split()[0],','.join(possible)]

def levels(feat):
    o,h,r,a,d=feat
    return [(),(o,),(o,h,r),(o,h,r,a,d)]

class Forecast:
    def __init__(self):
        self.history=defaultdict(lambda:defaultdict(list))
        self.counts=Counter()

    def add(self,feat,y,layout):
        assert feat is not None and isfinite(y) and 0<=y<=2.71000001
        for key in levels(feat):self.history[key][layout].append(y)

    def update(self,rows,sources,tok):
        paths=defaultdict(dict)
        for r in rows:
            z=parse(r,tok)
            i,t=r['i'],r['t']
            assert not z['hint'] and t not in paths[i]
            paths[i][t]=z
        for i,path in paths.items():
            hist=[]
            for t in range(13):
                if t not in path:break
                z=path[t]
                if not t:s=initial(z['words'])
                assert s['words']==z['words']
                after=apply(s,z['act'])
                assert abs(after['value']-s['value']-z['gain'])<1.e-7
                if len(z['menu'])>=2 and not opportunity(s,z['menu']):
                    self.counts['considered']+=1
                    if all(t+k in path for k in (1,2,3)):
                        feat=describe(after,path[t+1]['menu'],z['act'],hist)
                        y=fsum(path[t+k]['gain']*w for k,w in enumerate((1.,.9,.81),1))
                        self.add(feat,y,room(sources[i//4]))
                        self.counts['complete']+=1
                    else:self.counts['incomplete']+=1
                hist.append(z['act'])
                s=after

    def predict(self,feat):
        if feat is None:return (0.,0.)
        fit=[]
        for key in levels(feat):
            group=self.history.get(key,{})
            averages=[mean(group[k]) for k in sorted(group)]
            if not key:
                assert averages
                result=mean(averages)
            else:result=(fsum(averages)+fit[-1])/(1+len(averages))
            assert 0<=result<=2.710001
            fit.append(result)
        return fit[-1],fit[-2]

def ranking(fixed,history,features,tried):
    assert len(features)==len(tried)==2
    a,b=features
    k,l=history.predict(a),history.predict(b)
    u,v=fixed.predict(a),fixed.predict(b)
    delta=k[0]-l[0]
    return dict(M=abs(delta),F=abs(u[0]-v[0]),C=abs(k[1]-l[1]),H=int(tried[0]!=tried[1]),
                U=0.,O=abs((a[0] if a else 0)-(b[0] if b else 0))),[k[0],l[0]]
