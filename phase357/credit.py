"""First departure ends assistance. Credit each gain to the commands needed to reach it."""
from itertools import combinations
from statistics import mean
from math import comb

def game(records):
    assert len(records)>=2
    assert all(r['t']==t for t,r in enumerate(records))and not records[-1]['matched']
    outcomes=[0 if r['stop']else r['final']for r in records]
    needed=[not r['matched']for r in records[:-1]]
    assert all(need or a==b for need,a,b in zip(needed,outcomes[:-1],outcomes[1:],strict=True))
    return outcomes,needed

def play(outcomes,needed,mask):
    for j,x in enumerate(needed):
        if x and j not in mask:return outcomes[j]
    return outcomes[-1]

def marginal(outcomes,needed):
    direct=[];prior=[];share=[0.]*len(needed);chain=[0.]*len(needed)
    for j,missing in enumerate(needed):
        diff=outcomes[j+1]-outcomes[j]
        direct.append(diff)
        if missing:prior.append(j)
        if not diff:continue
        assert missing
        for t in prior:share[t]+=diff/len(prior)
        for t in range(j+1):chain[t]+=diff/(j+1)
    assert abs(sum(share)-sum(direct))<1.e-8 and abs(sum(chain)-sum(direct))<1.e-8
    return dict(P=share,D=direct,T=chain)

def expected(outcomes,needed):
    n=len(needed)
    totals=[0.]*(n+1);values=[0.]*n
    for k in range(n+1):
        for c in combinations(range(n),k):
            v=play(outcomes,needed,set(c))
            totals[k]+=v/comb(n,k)
            if k==n:continue
            for i in range(n):
                if i not in c:
                    values[i]+=(play(outcomes,needed,set(c)|{i})-v)/(n*comb(n-1,k))
    return totals,values

from collections import Counter,defaultdict
from random import Random
import math

STEPS=48
BALANCE=True
def simplex(a,amount):
    if amount==0:return [0.]*len(a)
    desc=sorted(a,reverse=True)
    level=max((math.fsum(desc[:j])-amount)/j for j in range(1,len(desc)+1))
    out=[max(0.,v-level)for v in a]
    assert abs(sum(out)-amount)<1.e-8
    return out

def order(ids):
    rng=Random(35641)
    queue=[];seq=[]
    assert ids
    for _ in range(4*STEPS):
        if not queue:
            queue=list(ids);rng.shuffle(queue)
        seq.append(queue.pop())
    return seq

def constrained(source,amounts,kinds,freq):
    # Dykstra projection in the inner product weighted by actual path counts.
    # One set fixes each path's mass, the other fixes totals per action verb.
    if not source:return [],0
    assert len(source)==len(amounts)==len(kinds)==len(freq)
    assert all(x>0 for x in amounts+freq)
    verbs=sorted({t for group in kinds for t in group})
    spans=[];pos={k:[]for k in verbs};w=[];target=Counter()
    for i,(a,g,c,f)in enumerate(zip(source,amounts,kinds,freq,strict=True)):
        assert len(a)==len(c)>0
        spans.append((len(w),len(w)+len(c)))
        for v in c:
            pos[v].append((len(w),f));target[v]+=f*g/len(c)
            w.append(0.)
    def deviations(y):
        return {k:math.fsum(y[j]*count for j,count in pos[k])-target[k]for k in verbs}
    x=[u for r in source for u in r];q=w[:];p=w[:]
    for it in range(1,20001):
        xp=[a+b for a,b in zip(x,p,strict=True)]
        at_path=[simplex(xp[i:j],t)for (i,j),t in zip(spans,amounts,strict=True)]
        y=[v for u in at_path for v in u]
        p=[a-b for a,b in zip(xp,y,strict=True)]
        yq=[a+b for a,b in zip(y,q,strict=True)]
        err=deviations(yq)
        new=yq[:]
        for v in verbs:
            offset=err[v]/sum(n for j,n in pos[v])
            for j,_ in pos[v]:new[j]-=offset
        q=[a-b for a,b in zip(yq,new,strict=True)]
        move=max(abs(a-b)for a,b in zip(x,new,strict=True))
        x=new
        if move<1.e-11 and max(map(abs,deviations(y).values()))<1.e-9:
            final=[[v if v>1.e-10 else 0. for v in a]for a in at_path]
            assert max(abs(sum(row)-t)for row,t in zip(final,amounts,strict=True))<1.e-8
            assert max(map(abs,deviations([t for a in final for t in a]).values()))<1.e-7
            return final,it
    raise ArithmeticError('action mass projection did not converge')

def slate(cal,sample,reps,record):
    data=sample['runs'];paths=cal['paths'];pool={}
    rows={(r['idx'],r['t'],r['rep']):r for r in data}
    assert len(data)==len(rows)==len(reps)*sum(x['length']+1 for x in paths)
    notes=[]
    for i,x in enumerate(paths):
        n=x['length']
        assert i==x['idx'] and 0<=x['q']<9 and x['stage']in(1,3) and n==len(x['verbs'])
        assert 3<=n<=6 and 0<=x['start']<=16-n
        for r in reps:
            samples=[rows[i,t,r]for t in range(n+1)]
            u,missing=game(samples)
            for t,h in enumerate(samples):
                assert h['stop']in(0,1) and h['final']in range(5) and 0<=h['extra']<=16-x['start']-t
                if h['matched']:
                    assert t<n and h['legal']==1 and h['extra']==0 and (h['stop'],h['final'])==(samples[t+1]['stop'],samples[t+1]['final'])
                if t<n:assert h['legal']in(0,1)
                if h['note']>=0:
                    assert record and t<n
                    notes.append(h['note'])
            g=u[-1]-u[0]
            values=marginal(u,missing)
            totals,true=expected(u,missing)
            assert max(abs(a-b)for a,b in zip(true,values['P'],strict=True))<1.e-8
            values['M']=[g*int(v)/max(1,sum(missing))for v in missing]
            values['U']=[g/n]*n
            pool[i,r]=dict(u=u,missing=missing,g=g,y=[a['note']for a in samples[:-1]],v=values,
                         random=totals)
    if record:assert sorted(notes)==list(range(len(cal['lengths'])))
    return pool

def choose(cal):
    paths=cal['paths'];p=slate(cal,cal,range(4),True)
    raw=[];aligned=[];use=[];verbs=[];sizes=[];solo=0;multi=0
    for i,x in enumerate(paths):
        n=x['length']
        alt=[[p[i,r]['y'][t]for r in range(4)if p[i,r]['y'][t]>=0]for t in range(n)]
        if min(map(len,alt))<2:continue
        for r in range(4):
            z=p[i,r]
            if min(z['y'])<0:continue
            aligned.append([i,r])
            if z['g']<=0:continue
            pairs=[a[(a.index(y)+1)%len(a)]for a,y in zip(alt,z['y'],strict=True)]
            assert all(y!=w for y,w in zip(z['y'],pairs,strict=True))
            use.append(dict(idx=i,rep=r,notes=z['y'],alt=pairs,g=z['g']))
            raw.append(z['v']);verbs.append(x['verbs']);sizes.append(z['g'])
            multi+=int(sum(z['missing'])>=2)
            solo+=int(sum(z['missing'])==1)
    parents=len({paths[z['idx']]['q']for z in use})
    distinct=len({z['idx']for z in use})
    valid=distinct>=8 and parents>=3 and multi>=12
    if valid:
        freq=Counter(order(list(range(len(use)))))
        counts=[freq[i] for i in range(len(use))]
        for k in ('U','D','M','T','P'):
            values=[x[k]for x in raw]
            if k=='U':allocation=values
            elif BALANCE:allocation,_=constrained(values,sizes,verbs,counts)
            else:allocation=[simplex(a,g)for a,g in zip(values,sizes,strict=True)]
            for row,v in zip(use,allocation,strict=True):
                assert all(t>=0 for t in v) and abs(sum(v)-row['g'])<1.e-7
                row[k]=[round(t,11) for t in v]
    return dict(use=use,parents=parents,aligned=aligned,distinct=distinct,solo=solo,multi=multi,ready=valid)

def schedule(cal,choice,tag):
    assert choice['ready']and tag in ('U','M','D','T','P','S')
    selected=choice['use']
    seq=iter(order(list(range(len(selected)))))
    scale=mean(x['g']for x in selected)
    batches=[]
    for _ in range(STEPS):
        group=[]
        for _ in range(4):
            entry=selected[next(seq)]
            refs=entry['alt'if tag=='S'else'notes']
            for j,w in zip(refs,entry['P'if tag=='S'else tag],strict=True):
                group.append((j,w/(4*scale),cal['lengths'][j]))
        batches.append(group)
    return batches

def ranking(u,missing,weight):
    # Average ties over all subsets at the boundary. Endpoints are excluded.
    n=len(missing);w=[round(v,7)for v in weight]
    scores=[]
    for size in range(1,n):
        limit=sorted(w,reverse=True)[size-1]
        strict={j for j,t in enumerate(w)if t>limit}
        ties=[j for j,v in enumerate(w)if v==limit]
        scores.append(mean(play(u,missing,strict|set(c))for c in combinations(ties,size-len(strict))))
    return mean(scores)

def audit(cal,val):
    choice=choose(cal);source=slate(cal,cal,range(4),True)
    check=slate(cal,val,(4,5),False);p=cal['paths']
    chosen=sorted({x['idx']for x in choice['use']})
    def effects(ids):
        a=Counter();per=Counter()
        for i in ids:
            for r in (4,5):
                z=check[i,r];u=z['u'];m=z['missing']
                no_entry=play(u,m,set(range(2,len(m))))
                a.update(dict(n=1,original=int(u[0]==4),forced=int(u[-1]==4),
                               start_only=int(u[2]==4),later_only=int(no_entry==4),
                               delta=u[-1]-u[0],early=u[2]-u[0],late=u[-1]-u[2],
                               needed=sum(m),both=int(sum(m)>=2),
                               enter=int(not any(m[:2])),scope=len(m)))
                per[p[i]['q']]+=u[-1]-u[0]
        return dict(count=dict(a),positive=sum(t>0 for t in per.values()),
                    parents=[[j,per[j]]for j in sorted(per)])
    data=effects(chosen)
    summary=dict(all=effects(range(len(p))),chosen=data,
            first=effects([i for i in chosen if p[i]['stage']==1]),
            second=effects([i for i in chosen if p[i]['stage']==3]))
    result=dict(choice=choice,summary=summary,signal=False)
    if not choice['ready']:return result
    scores={};mass={};details={}
    use=choice['use'];freq=Counter(order(list(range(len(use)))))
    for k in ('U','M','D','T','P'):
        table=defaultdict(list);q=Counter();m=Counter();res=[]
        for j,v in enumerate(use):
            ix=v['idx'];a=p[ix]
            table[ix].append(v[k])
            for verb,x in zip(a['verbs'],v[k],strict=True):
                m[verb]+=freq[j]*x
        for i,arr in sorted(table.items()):
            w=list(map(mean,zip(*arr,strict=True)))
            for r in (4,5):
                z=check[i,r]
                y=ranking(z['u'],z['missing'],w)
                if k=='U':assert abs(y-mean(z['random'][1:-1]))<1.e-8
                q[p[i]['q']]+=y;res.append(y)
        mass[k]={v:round(p0,6)for v,p0 in sorted(m.items())}
        details[k]=[[j,round(q[j],8)]for j in sorted(q)]
        scores[k]=round(mean(res),9)
    if BALANCE:
        assert all(abs(mass[k][v]-s)<=2.e-6 for k in mass for v,s in mass['U'].items())
    signal=(data['count']['delta']>0 and data['positive']>=3 and
            scores['P']>max(scores[k]for k in ('D','U','M','T')))
    result.update(signal=signal,scores=scores,parents=details,masses=mass)
    return result
