"""Exploratory summaries only. The decision gates stay in measure.py."""
import json
from pathlib import Path
from collections import Counter
from statistics import mean
from itertools import product
from math import comb

def extra(z):
    ids=z['selection']['use']
    v=[a for a in z['comparisons']['rows']if a['idx']in ids and a['rep']>=2]
    by=Counter()
    for a in v:
        by[a['f'],a['q']]+=a['forced']-a['plain']
    d=[x for x in by.values()if x]
    flip=sum(abs(sum(i*j for i,j in zip(b,d)))>=abs(sum(d))for b in product((-1,1),repeat=len(d)))/2**len(d)
    out=dict(pos=sum(x>0 for x in d),neg=sum(x<0 for x in d),flat=len(by)-len(d),p=flip,
             both_failed_rescued=sum(not a['start']and not a['plain']and a['forced']for a in v))
    if z['stage']!='completed':return out
    baseline=z['records']['n4']
    stats={}
    def by_parent(episodes):
        return {(f,q):[v['clean']for v in sorted(episodes,key=lambda y:y['r'])if v['f']==f and v['q']==q]
                for f in range(4)for q in range(4)}
    old=by_parent(baseline)
    for tag,eps in z['records'].items():
        now=by_parent(eps)
        pairs=[];expected=0.;delta=[];dist={0:1.}
        for k,x in old.items():
            y=now[k]
            n=len(x)
            assert len(y)==n==(8 if k[0]==0 else 4)
            delta.append(mean(y)-mean(x))
            pairs.extend(int(s*t)for s,t in zip(x,y,strict=True))
            a,b=sum(x),sum(y)
            expected+=a*b/n
            counts=Counter()
            for i in range(max(0,b-n+a),min(a,b)+1):
                chance=comb(a,i)*comb(n-a,b-i)/comb(n,b)
                for j,p in dist.items():counts[j+i]+=p*chance
            dist=counts
        def quantile(alpha):return min(n for n in dist if sum(p for k,p in dist.items()if k<=n)>=alpha)
        assert abs(sum(dist.values())-1)<1.e-9
        stats[tag]=dict(held=sum(pairs),random=expected,interval=[quantile(.025),quantile(.975)],
                  macro=mean(mean(y)for y in now.values()),gain=mean(delta),
                  signs=[sum(w>0 for w in delta),sum(w==0 for w in delta),sum(w<0 for w in delta)])
    out['old']=stats
    return out
if __name__=='__main__':
    print(json.dumps(extra(json.loads((Path(__file__).resolve().parent/'recorded/summary.json').read_text())),indent=2))
