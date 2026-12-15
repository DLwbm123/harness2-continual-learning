"""Frozen assignment, geometry and one-pair controls on the official test split."""
import sys
import numpy as np
import torch
import stream
from activation import load,opportunities,teach
from runner import tr

SEED=350
RAW=['O','P','F','Z','H','T','UF','UZ','UH','UT','QT','RT','JT','MT','NT',
     'AF','AZ','AH','AT','ET','IT','XT']
CORR=[(name+'c',RAW.index(name),RAW.index(name)) for name in ('H','T','UT','AT','ET')]
CORR+=[('Pc' if name=='H' else 'P'+name+'c',1,RAW.index(name)) for name in ('H','T','UT','AT','ET')]
CURVE=['P','T','UH','UT','MT','NT','AT','ET','IT','XT']


def representative(count,info):
    return count>0 and (info['schedule'][::2]>0).all()


def rotate(model,axis):
    a,b=model
    q=a.new_tensor([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]]).double()/2
    assert torch.equal(q.T@q,torch.eye(4,dtype=torch.float64,device=a.device))
    y=((q@a.double()).float(),(b.double()@q.T).float())
    err=(tr.row(y,axis)-tr.row(model,axis)).abs().max()
    assert err<1.e-5
    return y,float(err)


def branch(cache,bank,c,j,state,step,current,get_saved,probes,axis,earlier):
    items,info=opportunities(cache,bank,c,j,current,axis,earlier)
    first,n=get_saved()
    assert n==info['schedule'][0]
    items['H']=first if n else None
    plain5=step(state,4)
    p=step(plain5,5)
    paths,diags=teach(state,step,current,p,axis,items)
    xt,err=rotate(paths['U'][-1],axis) if n else (p,0.)
    info.update(transport=np.stack([diags[k] for k in 'HUQRJMNAEI']),rotation=np.array(err))
    models=[p,*paths['H'],*paths['U'],*[paths[k][-1] for k in 'QRJMN'],*paths['A'],
            paths['E'][-1],paths['I'][-1],xt]
    assert len(models)+1==len(RAW)
    return models,plain5,n,info


def confirm(batch,seed):
    global SEED
    assert seed in (350,351,352)
    SEED=seed
    stream.main(sys.modules[__name__],batch)
