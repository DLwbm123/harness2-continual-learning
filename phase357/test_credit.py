"""Verify the shortcut against all intervention subsets and projection against the exposure constraints."""
from random import Random
from collections import Counter
from credit import choose,play,expected,marginal,ranking,schedule,order,audit,BALANCE,STEPS

def check():
    rng=Random(357)
    for n in range(1,7):
        for _ in range(64):
            need=[rng.choice([True,False])for i in range(n)]
            u=[rng.randrange(5)]
            for t in need:u.append(rng.randrange(5)if t else u[-1])
            scores=marginal(u,need)
            rand,exact=expected(u,need)
            assert max(abs(a-b)for a,b in zip(scores['P'],exact,strict=True))<1.e-10
            if n>=2:
                assert abs(ranking(u,need,[1]*n)-sum(rand[1:-1])/(n-1))<1.e-10
    assert marginal([0,0,4],[True,True])['P']==[2.,2.]
    assert marginal([0,0,4],[False,True])['P']==[0.,4.]
    assert marginal([1,0,4],[True,True])['P']==[1.,2.]
    rows=[dict(idx=i,q=i%8,stage=1,start=0,length=4,verbs=['go','take','go','move'])for i in range(20)]
    def build(reps,cache):
        answer=[];notes=[]
        for i,x in enumerate(rows):
            for r in reps:
                n=x['length']
                # Include matched decisions, zero gain and an unaligned note.
                for j in range(n+1):
                    y=-1
                    if j<n and cache and (i,r,j)!=(1,0,2):
                        y=len(notes);notes.append(j+4)
                    value=4 if j>=n else (2 if j>=2 and i%3 else 0)
                    answer.append(dict(idx=i,rep=r,t=j,matched=int(j==0 and r%2==0),stop=0,
                                final=value,extra=int(j in (1,3)),legal=1 if j<n else -1,note=y))
        return dict(paths=rows,runs=answer,lengths=notes)
    cal=build(range(4),True);validation=build((4,5),False)
    res=audit(cal,validation);ch=res['choice']
    assert ch['ready']and len(ch['use'])==79
    schedules={k:schedule(cal,ch,k)for k in 'UMDTSP'}
    assert all(len(s)==STEPS for s in schedules.values())
    for x,y in zip(schedules['P'],schedules['S'],strict=True):
        assert all(a[0]!=b[0]and a[1:]==b[1:] for a,b in zip(x,y,strict=True))
    for x,y in zip(schedules['P'],schedules['D'],strict=True):
        assert all(a[0]==b[0]for a,b in zip(x,y,strict=True))
        assert abs(sum(a[1]for a in x)-sum(a[1]for a in y))<1.e-7
    print('exact coalitions, perturbation alignment and training schedule checked')

if __name__=='__main__':check()
