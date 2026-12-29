"""Small correctness checks on fabricated public transitions only."""
from compare import allocate,measure,analyze
from math import isclose
from value import Forecast,ranking
from statistics import mean

def smoke():
    assert allocate([.1,.3,.3,.3,.1])==[0.,2/3,2/3,2/3,0.]
    assert allocate([])==[]
    assert allocate([1,1,1,1])==[.5]*4
    f=Forecast()
    a=[1,0,0,'a','b']
    b=[0,0,0,'a','']
    f.add(a,.5,1)
    for _ in range(6):f.add(a,.9,2)
    assert all(isclose(x,.7) for x in f.predict(a))
    z=Forecast()
    z.add(a,1.,1)
    z.add(b,0.,1)
    x,y=z.predict(a)
    assert x>y>.75
    result,p=ranking(f,z,[a,b],[True,False])
    assert abs(result['F'])<1.e-10 and result['M']>0 and result['O']==result['H']==1
    assert z.predict(None)==(0.,0.)
    def fake(k,scale,t=3):return dict(gain=[0.,k*scale if t>1 else 0.,0.],usable=t,o=k)
    obs={(h,k):fake(k,.5) for h in (0,1) for k in (0,1)}
    entry=dict(available=[0,1],scores=result)
    v=measure(entry,obs)
    assert isclose(v['I'],.45**2) and isclose(v['transfer01'],.45) and v['same']==1
    obs[0,1]['usable']=1
    zero=measure(entry,obs)
    assert zero['truncated']==1 and zero['I']==0 and zero['one_zero']==1
    obs[0,1]=fake(1,.5)
    obs[1,0]['gain']=[0.,1.,0.]
    assert isclose(measure(entry,obs)['I'],-.45**2)
    mock=dict(history=[{},{}],layout={},follow=[])
    for j in range(2,6):
        scenes=[4*j+i for i in range(2 if j==4 else 4)]
        rows=[]
        for i in scenes:
            mock['layout'][i]=i
            for rank in range(3):
                scores={k:float(rank==0) if k=='M' else 0. for k in 'MFCOHU'}
                rows.append(dict(key=[i,rank],scores=scores,available=[0,0]))
                for h in (0,1):
                    for k in (0,1):
                        r=fake(k,float(rank==0))
                        r.update(scene=i,rank=rank,h=h,cmd=k,o=0)
                        mock['follow'].append(r)
        mock['history'].append(dict(scenes=scenes,ranking=rows))
    s=analyze(mock)
    assert s['pass_practice'] and s['counts']['budget']==14
    assert isclose(s['relative']['O']['gain']['I'],.54)
    for r in mock['follow']:r['gain']=[0.]*3
    assert not analyze(mock)['pass_practice']
    print('shrinkage, allocation, direction, truncation and gate checks passed')

if __name__=='__main__':smoke()
