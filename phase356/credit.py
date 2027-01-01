"""Pair continuations in absolute time. Assign an observed total improvement to actions."""
import math
from statistics import mean
from random import Random
from collections import Counter

def allocate(increments):
    return simplex(increments,max(0.,sum(increments)))

def simplex(a,amount):
    if amount==0:return [0.]*len(a)
    desc=sorted(a,reverse=True)
    level=max((sum(desc[:j])-amount)/j for j in range(1,len(desc)+1))
    out=[max(0.,v-level)for v in a]
    assert abs(sum(out)-amount)<1.e-8
    return out

def order(ids):
    rng=Random(35641)
    queue=[];seq=[]
    assert ids
    for _ in range(96):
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

def values(cal,sample,replicas):
    seg=cal['paths'];meta=cal['available'];records=sample['runs']
    rows={(x['idx'],x['t'],x['rep']):x for x in records}
    assert len(rows)==len(records)==len(replicas)*sum(x['length']+1 for x in seg)
    answers={}
    for z in seg:
        i=z['idx'];n=z['length']
        curves=[];clean=[];reused=[0]*n
        for r in replicas:
            path=[rows[i,t,r]for t in range(n+1)]
            for j,x in enumerate(path):
                assert 0<=x['extra']<=16-meta[i]['start']-j
                assert x['stop']in(0,1)and x['final']in range(5)
                if x['matched']:
                    assert j<n and x['extra']==0 and (x['final'],x['stop'])==(path[j+1]['final'],path[j+1]['stop'])
                    reused[j]+=1
            v=[0 if x['stop']else x['final'] for x in path]
            curves.append(v);clean.append([int(c==4)for c in v])
        u=[mean(a)for a in zip(*curves,strict=True)]
        a=[y-x for x,y in zip(u[:-1],u[1:],strict=True)]
        assert sum(a)==u[-1]-u[0]
        answers[i]=dict(value=u,delta=a,shared=reused,gain=u[-1]-u[0],clean=[sum(a)for a in zip(*clean,strict=True)])
    return answers

def choose(cal):
    meta=cal['available'];paths=cal['paths'];views=cal['views']
    assert all(v['idx']==i and 0<=v['q']<9 and v['stage']in(1,3)and v['kind']in(0,v['stage'])and 1<=v['start']<=12 for i,v in enumerate(meta))
    assert all(0<z['length']<=4 for z in paths)
    for k in ('original','single'):
        assert len(cal[k])==2*len(meta) and {(z['idx'],z['rep'])for z in cal[k]}=={(i,r)for i in range(len(meta))for r in (0,1)}
    ranked=sorted((z['idx'],z['length'],z['rep'])for z in cal['single']if z['success'])
    winners={}
    for i,n,r in ranked:winners.setdefault(i,(n,r))
    assert [(z['idx'],z['length'],z['rep'])for z in paths]==[(i,*v)for i,v in winners.items()]
    assert [(r['idx'],r['t'])for r in views]==[(z['idx'],j)for z in paths for j in range(z['length'])]
    notes=[k for z in views for k in z['notes']]
    assert notes==list(range(len(notes)))
    assert all(0<=z['bad']+z['hit']<=4 and 0<=len(z['notes'])<=4 for z in views)
    fit=values(cal,cal,range(4))
    verbs={(x['idx'],x['t']):x['verb']for x in views}
    use=[];alloc=[];aligned=[];groups=[];raw=[];permuted=[];amounts=[]
    for x in paths:
        i=x['idx'];n=x['length']
        if not all(len(r['notes'])>=2 for r in views if r['idx']==i):continue
        aligned.append(i)
        h=fit[i];g=h['gain']
        if g<=0:continue
        raw.append(h['delta']);amounts.append(g)
        shuffled=list(h['delta'])
        Random(35631+i).shuffle(shuffled)
        permuted.append(shuffled)
        groups.append([verbs[i,j]for j in range(n)])
        use.append(i)
    if use:
        counts=Counter(order(use))
        exposures=[counts[i]for i in use]
        p,_=constrained(raw,amounts,groups,exposures)
        s,_=constrained(permuted,amounts,groups,exposures)
        for j,i in enumerate(use):
            n=len(raw[j])
            alloc.append(dict(idx=i,P=p[j],S=s[j],U=[amounts[j]/n]*n,D=allocate(raw[j])))
    parents=len({meta[i]['q'] for i in use})
    return dict(use=use,parents=parents,aligned=aligned,weights=alloc,
          ready=len(use)>=8 and parents>=3 and sum(len(t['P'])>=2 for t in alloc)>=5)

def schedule(cal,choice,tag):
    assert tag in ('B','U','D','S','P') and choice['ready']
    views={(x['idx'],x['t']):x for x in cal['views']}
    lengths={z['idx']:z['length']for z in cal['paths']}
    ids=choice['aligned']if tag=='B' else choice['use']
    if tag=='B':
        weights={i:[1./lengths[i]]*lengths[i]for i in ids}
    else:
        w={x['idx']:x[tag]for x in choice['weights']}
        scale=mean(sum(b)for b in w.values())
        weights={i:[v/scale for v in a]for i,a in w.items()}
    stream=iter(order(ids));visits=Counter();batches=[]
    for step in range(24):
        group=[]
        for _ in range(4):
            i=next(stream)
            for j,x in enumerate(weights[i]):
                options=views[i,j]['notes'];k=options[visits[i]%len(options)]
                group.append((k,x/4.,views[i,j]['length']))
            visits[i]+=1
        assert sum(z[1]for z in group)>0.
        batches.append(group)
    return batches

def audit(cal,validation):
    initial=values(cal,cal,range(4));independent=values(cal,validation,range(4,6))
    meta=cal['available'];choice=choose(cal);use=choice['use']
    def coverage(arm):
        items=cal[arm]
        return dict(passed=[sum(x['success']for x in items if x['idx']==i)for i in range(len(meta))],
              invalid=sum(x['invalid']for x in items),steps=sum(x['length']for x in items))
    def stats(ids):
        count=Counter();shift=Counter()
        for i in ids:
            y=independent[i];v=meta[i]
            count.update(dict(n=1,total=y['gain'],train=initial[i]['gain'],positive=int(y['gain']>0),
                 zero=int(y['gain']==0),negative=int(y['gain']<0),early=y['delta'][0],later=sum(y['delta'][1:]),
                 old=y['clean'][0],final=y['clean'][-1],solo=y['clean'][1]))
            shift[v['q']]+=y['gain']
        return dict(panel=dict(count),positive=sum(x>0 for x in shift.values()),negative=sum(x<0 for x in shift.values()),
                    parents=[[i,shift[i]]for i in sorted(shift)])
    credit={k:[]for k in ('U','D','S','P')}
    supported=nontrivial=changed=0;maximum=0.
    counts=Counter(order(use))if use else Counter()
    seen={(x['idx'],x['t']):x['verb']for x in cal['views']}
    totals={k:Counter()for k in credit}
    for w in choice['weights']:
        i=w['idx'];y=independent[i]
        maximum+=sum(w['P'])
        nontrivial+=int(max(w['P'])-min(w['P'])>1.e-8)
        supported+=sum(v>0 for v in w['P'])
        changed+=int(max(abs(a-b)for a,b in zip(w['P'],w['D'],strict=True))>1.e-6)
        for k in credit:
            for t,wt in enumerate(w[k]):totals[k][seen[i,t]]+=counts[i]*wt
            credit[k].append(sum(a*b for a,b in zip(y['delta'],w[k],strict=True)))
    scores={k:round(math.fsum(v)/maximum,9)if maximum else 0. for k,v in credit.items()}
    assert all(abs(totals[k][v]-base)<1.e-6 for k in ('P','S')for v,base in totals['U'].items())
    masses={k:{v:round(t,6)for v,t in sorted(s.items())}for k,s in totals.items()}
    accepted=stats(use)
    net=accepted['panel'].get('total',0)
    signal=(choice['ready']and net>0 and accepted['positive']>=3 and nontrivial>=5 and changed>0 and
            scores['P']>max(0,scores['S'],scores['U']))
    kinds=dict(all=list(initial),selected=use,other=[i for i in initial if i not in use],
               missed=[i for i in use if meta[i]['invalid']],fresh=[i for i in use if not meta[i]['invalid']],
               first=[i for i in use if meta[i]['stage']==1],second=[i for i in use if meta[i]['stage']==3])
    return dict(choice=choice,signal=bool(signal),unique=nontrivial,changed=changed,masses=masses,positive_positions=supported,
       scores=scores,total=maximum,summary={k:stats(t)for k,t in kinds.items()},
       original=coverage('original'),single=coverage('single'))
