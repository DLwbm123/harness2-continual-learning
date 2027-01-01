"""Synthetic invariants. Marginal releases must telescope to the path effect."""
from credit import allocate,choose,values,audit,constrained,schedule
import random

def test():
    rng=random.Random(356)
    for n in (1,2,3,4):
        for _ in range(128):
            a=[rng.randint(-8,8)/4 for _ in range(n)]
            w=allocate(a)
            assert min(w)>=0 and abs(sum(w)-max(0.,sum(a)))<1.e-9
            if sum(a)>0:
                level=max(x-y for x,y in zip(a,w,strict=True))
                assert all(abs(max(0.,x-level)-y)<1.e-9 for x,y in zip(a,w,strict=True))
    N=8
    panel=[dict(idx=i,q=i,start=4,stage=1,kind=1,invalid=0)for i in range(N)]
    proposal=[dict(idx=i,rep=r,length=2,success=1,invalid=0)for i in range(N)for r in range(2)]
    paths=[dict(idx=i,rep=0,length=2)for i in range(N)]
    views=[dict(idx=i,t=j,bad=0,hit=0,length=2,verb=str(j),notes=[4*i+2*j,4*i+2*j+1])for i in range(N)for j in (0,1)]
    def create(rs,positive):
        return [dict(idx=i,t=j,rep=r,extra=0 if j!=a else 1,matched=int(j==0 and a==1),
                     stop=0,final=4 if j>a else 0)for i in range(N)for a in [positive if i<6 else 1-positive] for j in range(3)for r in rs]
    cal=dict(available=panel,views=views,paths=paths,original=proposal,single=proposal,runs=create(range(4),1))
    assert choose(cal)['ready']
    assert values(cal,cal,range(4))[0]['delta']==[0,4]
    assert audit(cal,dict(runs=create((4,5),1)))['signal']
    assert not audit(cal,dict(runs=create((4,5),0)))['signal']
    z=choose(cal)
    a=[(j,v)for g in schedule(cal,z,'P')for j,v,n in g]
    b=[(j,v)for g in schedule(cal,z,'U')for j,v,n in g]
    assert [j for j,v in a]==[j for j,v in b]and abs(sum(v for _,v in a)-24.)<1.e-8
    for k in range(2):
        assert abs(sum(w for j,w in a if j%4//2==k)-12.)<1.e-6
    y,_=constrained([[2.,0.],[0.,1.]],[2.,1.],[['a','b'],['a','b']],[3,2])
    assert abs(y[0][0]-4/3)<1.e-7 and y[1][0]<1.e-7
    print('allocation, selection and held-out direction checked')

if __name__=='__main__':test()
