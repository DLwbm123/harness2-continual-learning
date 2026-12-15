"""Label-free sensitivity at the raw Y/N level. Old tasks are counted once per seed."""
from report import REC,save
from confirmation_report import TRIALS
import numpy as np
import json
from pathlib import Path

ROOT=REC.parents[1]/'runs'/'phase210'


def calculate():
    result=[]
    for i,pair in enumerate(TRIALS):
        item=dict(seed=350+i,old=[],new=[])
        for alias in ('old','new'):
            for c in (0,1):
                stats=[]
                for n in (pair[:1] if alias=='old' else pair):
                    data=json.loads((ROOT/str(n)/'complete.json').read_text())
                    assert data['seed']==350+i
                    with np.load(ROOT/str(n)/f'out{c}.npz') as x:
                        if alias=='old':
                            early,last=x['before'],x['final']
                        else:
                            early,last=x['pretransfer'][:,:,:,:,0],x['transfer'][:,:,:,0]
                        values=np.concatenate([early,last[:,:,None]],2)
                        idx=[data['arms'].index(k) for k in ('UT','XT','P','UH')]
                        a=values[:,:,:,idx[0]]
                        counts=np.stack([(a!=values[:,:,:,k]).sum((1,3)) for k in idx[1:]],1)
                        assert not counts[:,0,0].any()
                        stats.append((a.shape[1]*a.shape[-1],counts,x['rotation'].max()))
                item[alias].append(dict(positions=sum(k[0] for k in stats),
                    counts=sum(k[1] for k in stats),max_row_error=max(k[2] for k in stats)))
        result.append(item)
    return result


if __name__=='__main__':
    result=calculate()
    save('rotation.json',result)
    for k in ('old','new'):
        x=sum(b['counts'] for s in result for b in s[k])
        print(k,sum(b['positions'] for s in result for b in s[k]),x.tolist())
