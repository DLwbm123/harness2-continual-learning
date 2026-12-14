"""Same post-training contribution estimator across two fixed adaptation objectives."""
from pathlib import Path
import time
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'trial153'))
from shared import HERE,ROOT,m,setup,done,write_group
from allowed import Censored
import update


def main():
    start=time.time()
    data=ROOT/'trial166'
    assert (data/'exit1').read_text().strip()=='0' and not (HERE/'train.npz').exists()
    cache,groups,all_plans=setup()
    with np.load(data/'base.npz') as z:
        rr,base=z['rows'],z['margin']>0
    idx=np.arange(2*len(rr))+len(cache.rr)
    for k in (0,8):
        rr[:,0]=-5-int(k>0)
        cache.rr=np.concatenate([cache.rr,rr])
        for attr,v in zip(('main','skip','ids','z'),m.load(data/f'f{k}.pt')):
            setattr(cache,attr,torch.cat([getattr(cache,attr),v]))
    cache.choose(all_plans[0][0][0][0])
    diff=np.sum(cache.predict(m.initial(),idx).reshape(2,-1)!=base,1)
    assert diff.max()<.001*len(rr)
    for c,group in enumerate(groups):
        plans=all_plans[c]
        targets=[Censored(q[0]) for q in group]
        probes=[Censored(q[2]) for q in group]
        final=[]
        with np.load(ROOT/'trial156'/f'out{c}.npz') as earlier,np.load(ROOT/'trial163'/f'out{c}.npz') as later:
            raw={k:earlier['small_'+k] for k in ('post','final')}
            interval={k:later[k] for k in ('post','final','keep','counts')}
        for cond in range(2):
            need=True
            records=[]
            for j in range(64):
                r=update.run(cache,c,j,plans,targets,probes,idx,need,original=cond==0,prefix=f'c{cond}_')
                assert np.array_equal(r['counts'],interval['counts'][j])
                if cond==0:
                    for k in raw:
                        assert np.array_equal(r[k][1:3],raw[k][j,:2])
                    for k in ('transfer','post','final'):
                        assert np.array_equal(r[k][0],r[k][1])
                else:
                    for k in interval:
                        assert np.array_equal(r[k],interval[k][j])
                if r['keep'][2] and r['beta'].max()>0:
                    need=False
                for k in ('transfer','post','final'):
                    r[k]=r[k][1:]
                r['transfer']=r['transfer'].reshape(8,2,-1).transpose(1,0,2)
                records.append(r)
                if j%16==15:
                    print('progress',c,cond,j+1,round(time.time()-start,1),flush=True)
            final.append({k:np.stack([r[k] for r in records]) for k in records[0]})
        write_group(c,order=cache.order,**{k:np.stack([r[k] for r in final]) for k in final[0]})
    done(start,train_gt=False,arms=['O','T','P','F','K','Q','S','G'],mismatch=diff.tolist(),streams=128)


if __name__=='__main__':
    main()
