"""Inclusion weights, paired truncation, and task-dependent interpretation of the same event."""
from compare import scene
from math import isclose

def weights():
    # Two discordant states are fully enumerated; only 10/30 agreeing states are sampled.
    negative=[(0,0,0,1,0,0,0,0,0,0,0,0),(1,0),0,0,[],[],0,1,0]
    positive=[(0,0,0,1,0,0,1,0,0,0,0,0),(0,1),0,0,[],[],0,1,0]
    sample=[[positive,[[[3,0,0,0],[3,1,0,0]]]]]*2+[[negative,[[[3,1,0,0],[3,0,0,0]]]]]*10
    g=dict(family=2,scene=0,fresh=True,layout=3,n=32,hist=[(positive,2),(negative,30)],sampled=sample)
    full=scene(g)
    report=scene(g,[0])
    assert isclose(report['score']['PK-PS'],2/32)
    assert isclose(report['score']['K-U'],-28/32)
    assert isclose(report['score']['PK-random'],2/32+(2/32)*(28/32))
    assert report['score']==full['score']
    for d,p in sample[:2]:p[0][0]=[1,0,0,0]
    assert scene(g,[0])['score']['PK-PS']==2/32
    assert scene(g,[0],True)['score']['PK-PS']==0.
    print('conditional sampling and truncation checks passed')

def effect():
    from effects import template,value,Calibration
    from select_action import initial
    from scope import stratify
    t=template('cup 1',['cool cup 1 with fridge 1','move cup 1 to shelf 1'])
    s=initial({'cool','glass','cabinet'})
    s.update(held='glass 3',taken={'glass 3'},value=1/3)
    assert value(s,t,set())==1.
    s['words']={'heat','glass','cabinet'}
    assert value(s,t,set())==0.
    c=Calibration()
    row=dict(role='A',group=['go',0],room=2,policy=dict(E=0,S=0,K=1,L=0),o=[1,0],margin={'K':.2})
    c.add([row]*8)
    assert isclose(c.adjusted('K',row['group'],.2),-.4)
    x=stratify([dict(policy=dict(PK=0,PS=int(i<2))) for i in range(32)],0)
    assert len(x)==12 and x[:2]==[0,1]
    print('query compatibility, correction by layout and preselection passed')

if __name__=='__main__':
    import sys
    weights()
    if '--model-free' in sys.argv:effect()
