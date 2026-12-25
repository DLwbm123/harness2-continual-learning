"""CPU behavioral checks. No environment, model download or benchmark labels."""
import random
import numpy as np
import torch
from policy import Agent,Bank
from events import credits

class Tiny(Agent):
    def __init__(self):
        self.chars='abc'
        self.head=torch.tensor([[1.,0.],[0.,1.],[-1.,-1.]])
        self.params=[torch.nn.Parameter(torch.tensor([[.05,.2],[.1,-.15]]))]
        self.opt=torch.optim.AdamW(self.params,lr=3e-4,weight_decay=0.)
    def encode(self,s,example):
        return [1.,0.2*len(s['actions'])]
    def forward(self,rows):
        return torch.tensor(rows)@self.params[0]

def trace(model,bank,arm):
    menu=['go to table 1','take cup 1 from table 1','look']
    ss=[dict(menu=menu[:2+i%2],words={'cup','table'},held=None,changed=set(),value=0.,
             guided=i%4>=2,actions=[],rng=random.Random(i+15),permutation_seed=100*i)
         for i in range(8)]
    frames=[]
    for t in range(4):
        ids=[i for i in range(8) if i!=7 or t<2]
        acts,b=model.sample([ss[i] for i in ids],bank,arm,True)
        frames.append((ids,b))
        for i,a in zip(ids,acts):
            assert a<len(ss[i]['menu'])
            ss[i]['actions'].append(ss[i]['menu'][a])
        if t==0:ss[0]['value']=.5
        if t==1:ss[7]['value']=.5
        if t==2:ss[4]['value']=.5
    return frames,[s['value'] for s in ss],ss

def check():
    torch.set_num_threads(1)
    m=Tiny()
    b=Bank()
    logs,r,s=trace(m,b,'M')
    d,teach,alive,q=credits(logs,r)
    assert alive.sum()==30 and not alive[2,7] and not alive[3,7]
    assert q[0,0]==.5 and q[1,0]==0 and q[0,4]>.4
    assert not (d[(q==0)&alive]>0).any()
    assert all(not z[2].any() for _,z in logs)
    before=m.params[0].detach().clone()
    result=m.update(logs,r,4,b)
    assert result['norm']>0 and result['max_error']==0 and result['optimistic_tail']==0
    assert (m.params[0]!=before).any() and np.allclose(b.w,0)
    b.commit()
    assert b.count>0 and not np.allclose(b.w,0)
    saved=Bank()
    saved.load(b.pack())
    x,treated=saved.encode(s,'M',3)
    _,randomized=b.encode(s,'P',3)
    assert (np.abs(treated)>1e-6).any()
    assert np.allclose(treated[[0,1,4,5]],0.)
    assert np.allclose(np.sort(treated),np.sort(randomized))
    assert np.max(np.abs(treated))<=1.251
    for arm in 'AMDP':
        logs,r,_=trace(m,b,arm)
        res=m.update(logs,r,4,b)
        assert res['max_error']<1e-6 and res['step_kl']<=.02
        assert (res['optimistic_tail']>0)==(arm=='A')
    logs,r,_=trace(m,b,'M')
    # All-zero trajectories must not trigger a parameter update.
    for _,frame in logs:frame[6][:]=0.
    p=m.params[0].detach().clone()
    assert m.update(logs,[0.]*8,4,b)['active']==0
    assert torch.equal(p,m.params[0])

if __name__=='__main__':
    check()
    print('OK')
