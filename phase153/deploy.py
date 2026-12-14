"""Actual per-path prefill with no history, selection module or training data in the inputs."""
import sys
import time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'trial153'))
from shared import HERE,ROOT,done,m,write_group
from forward import Runner
from inputs import fresh,previous

TRAIN=ROOT/'trial158'
DATA=ROOT/'trial159'
JOBS=tuple(range(0,16,2))
LEVELS=(23,47)


def atomic_npz(path,**x):
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as handle:
        np.savez_compressed(handle,**x)
    tmp.replace(path)


def frozen(runner,old,questions):
    z,ids=runner.apply(47,None,None,questions)
    with np.load(DATA/'base.npz') as r:
        assert len(r['pred'])==len(z)
        flips=int(((z>0)!=r['pred']).sum())
        assert flips<.002*len(z)
    zero=[]
    for tasks in old:
        zero.append(np.concatenate([runner.apply(47,None,None,q)[0]>0 for q in tasks]))
    return z,ids,zero,flips


def predict(runner,layer,c,j,order,old,new,z0,ids0):
    ids,a,b,mapping=m.load(TRAIN/f'p{layer}_{c}_{j}.pt')
    mapping=mapping.cpu().numpy()
    assert (mapping[:6,0]==mapping[:6,2]).all()
    assert len(a)==len(b)==len(np.unique(mapping))
    assert float(b.norm())>0
    post=[None]*8
    end=[None]*8
    steps=0
    last=mapping[-1]
    for t,task in enumerate(order):
        batch=old[task]
        result={}
        for k in np.unique(np.r_[mapping[t],last]):
            z,_=runner.apply(layer,ids,m.at((a,b),k),batch)
            result[k]=z>0
            steps+=len(z)
        post[task]=np.stack([result[k] for k in mapping[t]])
        end[task]=np.stack([result[k] for k in last])
    assert np.array_equal(post[order[-1]],end[order[-1]])
    outcomes={}
    diag={}
    for k in np.unique(last):
        z,route=runner.apply(layer,ids,m.at((a,b),k),new)
        outcomes[k]=z>0
        same=(np.sort(ids0,1)==np.sort(route,1)).all(1)
        flips=((z>0)!=(z0>0))
        if layer==47:
            assert same.mean()>.998
        diag[k]=[1-same.mean(),flips.mean(),np.abs(z-z0).mean(),np.sqrt(np.mean((z-z0)**2))]
        steps+=len(z)
    return dict(post=np.concatenate(post,1),final=np.concatenate(end,1),
                transfer=np.stack([outcomes[k] for k in last]),diag=np.stack([diag[k] for k in last]),
                mapping=mapping,positions=steps)


def main():
    start=time.time()
    assert torch.cuda.device_count()==1 and not (HERE/'complete.json').exists()
    for d in (TRAIN,DATA):
        assert (d/'exit1').read_text().strip()=='0' and (d/'complete.json').exists()
    assert not any((HERE/k).exists() for k in ('labels.json','local_ids.json','events.npz','train.npz'))
    rows,new=fresh(DATA)
    with np.load(DATA/'base.npz') as z:
        assert np.array_equal(rows,z['rows'])
    old=[]
    for c in range(2):
        rr,questions=previous(c)
        old.append([[questions[i] for i in np.flatnonzero(rr[:,1]==t)] for t in range(8)])
    runner=Runner()
    z0,ids0,zero,flips=frozen(runner,old,new)
    total=len(new)+sum(len(q) for group in old for q in group)
    print('frozen',flips,total,round(time.time()-start,1),flush=True)
    for c in range(2):
        with np.load(TRAIN/f'out{c}.npz') as z:
            orders,expected=z['order'],z['mapping']
        results=[]
        for i,layer in enumerate(LEVELS):
            run=[]
            for j,order in zip(JOBS,orders):
                path=HERE/f'r{layer}_{c}_{j}.npz'
                if not path.exists():
                    x=predict(runner,layer,c,j,order,old[c],new,z0,ids0)
                    atomic_npz(path,**x)
                with np.load(path) as z:
                    r={k:z[k] for k in z.files}
                assert np.array_equal(r['mapping'],expected[i,j//2])
                run.append(r)
                total+=int(r['positions'])
                print('evaluated',c,layer,j,int(r['positions']),total,round(time.time()-start,1),flush=True)
            results.append({k:np.stack([r[k] for r in run]) for k in run[0]})
        write_group(c,order=orders,old0=zero[c],base=z0>0,
                    **{k:np.stack([r[k] for r in results]) for k in results[0]})
    done(start,positions=total,layers=list(LEVELS),arms=['U','T','K'],base_flips=flips,native=True)
    runner.close()


if __name__=='__main__':
    main()
