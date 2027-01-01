"""Choose a start before sampling the current batch. All four continuations share it."""
from random import Random
from pathlib import Path

TRAIN=('R','B','S','P')
# An entry of 0 is an opening, positive entries are the three compulsory probes.
# Negative values limit how far along the teacher path an adaptive start may be.
PLAN=(0,3,2,0,1,-3,0,-2,-1,0,0,0)
ROUNDS=len(PLAN)
N=4
def arms():
    return ('G4',)+TRAIN

def label(k,n):
    assert k in TRAIN and 0<=n<=ROUNDS
    return 'G4'if not n else k if n==ROUNDS else k+str(n)

def path(k,n):
    assert k in TRAIN and 1<=n<=ROUNDS
    return Path('output')/('group'+k+str(n)+'.json')

def select(candidates):
    # Use a nested path that reached the furthest milestone before the time cap.
    assert len(candidates)==72
    assert {(x['q'],x['rep'])for x in candidates}=={(j,k)for j in range(9)for k in range(8)}
    def key(x):
        a=x['cuts'];assert len(a)==4 and a[0]==0
        assert 0<=max(a)<=x['steps']<=8
        return (-sum(i>0 for i in a),max(a),x['rep'])
    return [min([x for x in candidates if x['q']==j],key=key)for j in range(9)]

def assignment(k,n,selected,past):
    assert k in TRAIN and len(selected)==9 and len(past)==n-1
    target=0 if k=='R'else PLAN[n-1]
    result=[]
    for q,choice in enumerate(selected):
        assert choice['q']==q
        pos=choice['cuts']
        menu=[i for i in range(abs(target)+1)if not i or pos[i]>0]
        if target>=0:decision=max(menu)
        else:
            counts={i:[0,0]for i in menu}
            for prev in past:
                entry=prev[q];assert entry['q']==q
                if entry['stage']in counts:
                    pair=counts[entry['stage']];pair[0]+=entry['success'];pair[1]+=N
            def key(i):
                w,total=counts[i]
                assert total>0
                p=(w+.5)/(total+1)
                return p*(1-p),-pos[i],-i
            decision=max(menu,key=key)
        result.append(dict(q=q,stage=decision,t=pos[decision],rep=choice['rep']))
    return result

def shuffle(q,n):
    a=list(range(N));Random(359000+n*100+q).shuffle(a)
    return a

def summarize(train,tag,n):
    assert len(train)==9*N and tag in TRAIN
    result=[]
    for q in range(9):
        g=[s for s in train if s['q']==q]
        assert [s['rep']for s in g]==list(range(N))
        for key in ('stage','cut','pre','source'):
            assert len({s[key]for s in g})==1
        actual=[s['actual']for s in g]
        perm=shuffle(q,n)if tag=='S'else list(range(N))
        labels=[s['reward']for s in g]
        assert labels==[actual[i]for i in perm]
        assert all(s['n']+s['cut']<=16 and s['fallback']+s['unaligned']+len(s['rows'])==s['n']for s in g)
        result.append(dict(q=q,stage=g[0]['stage'],t=g[0]['cut'],pre=g[0]['pre'],rep=g[0]['source'],
             scores=actual,assigned=labels,success=sum(s['clean']for s in g),strict=sum(s['strict']for s in g),
             progress=[s['end_level']for s in g],actions=sum(s['n']for s in g),tokens=sum(s['tokens']for s in g),
             bad=sum(s['fallback']for s in g),dropped=sum(s['unaligned']for s in g),
             targets=sum(len(r['y'])for s in g for r in s['rows'])))
    return result

def grouped(rows):
    return dict(groups=len(rows),mixed=sum(0<g['success']<N for g in rows),
        progress=sum(len(set(g['scores']))>1 for g in rows),
        released=sum(g['t']>0 for g in rows),prefix=N*sum(g['t']for g in rows),
        altered=sum(g['assigned']!=g['scores']for g in rows),
        score=round(sum(sum(g['scores'])for g in rows)/(N*len(rows)),6)if rows else None,
        **{key:sum(g[key]for g in rows)for key in ('success','strict','bad','actions','tokens','dropped','targets')})
