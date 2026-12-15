"""Four descendants per sequence, with paired evidence observed before and after tasks 7 and 8."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'trial153'))
from shared import ROOT,HERE,m,prior,setup,done,write_group,fit_trace
from allowed import Censored
import transport as tr
import update
import estimate as est

ARMS=list('OPFSGJMDVBAN')


def extend(cache,data,tag):
    folder=ROOT/('trial'+str(data))
    assert (folder/'exit1').read_text().strip()=='0'
    with np.load(folder/(tag+'.npz')) as a:
        rr,z=a['rows'],a['margin']
    idx=np.arange(len(rr))+len(cache.rr)
    cache.rr=np.concatenate((cache.rr,rr))
    for name,y in zip(('main','skip','ids','z'),m.load(folder/(tag+'.pt'))):
        x=getattr(cache,name)
        setattr(cache,name,torch.cat([x,y.to(x.dtype)]))
    cache.active=None
    return idx,z


def inputs(cache,plans,job,twice,replay=None):
    ids,_=extend(cache,169,'contrast')
    rows=cache.rr[ids]
    pairs={}
    for spec in np.unique(rows[:,1]):
        group=[]
        for k in range(2):
            mask=(rows[:,1]==spec)&(rows[:,3]==k)
            assert np.array_equal(rows[mask,5].reshape(-1,2),np.tile([1,0],(mask.sum()//2,1)))
            group.append(ids[mask])
        pairs[spec]=group
    fresh=[]
    base=[]
    for t in (['primary','secondary'] if twice else ['primary']):
        idx,z=extend(cache,job,t)
        fresh.append(idx)
        base.append(z>0)
        assert all(k not in pairs for k in np.unique(cache.rr[idx,5]))
    cache.choose(plans[0][0][0][0])
    all_idx=np.concatenate(fresh)
    values=cache.predict(m.initial(),all_idx) if replay is None else replay(cache,all_idx)
    mismatch=(values.reshape(len(fresh),-1)!=base).sum(1)
    assert mismatch.max()<.001*len(fresh[0])
    return pairs,np.stack(fresh),mismatch


def sequence(cache,c,j,plans,targets,original):
    order=cache.order[j]
    seq=[plans[t] for t in order]
    active=cache.choose(seq[0][0][0])
    paths={0:m.initial()}
    counts=np.zeros(2,int)
    frames=[]
    post=[None]*8
    for t,(ordinary,_,test) in enumerate(seq):
        obj=targets[order[t]]
        teaching=None
        if 4<=t<=5:
            lesson,counts[t-4]=prior.lesson(cache,ordinary,c,j,t-4)
            if counts[t-4]:
                teaching=lesson
        new={}
        for k,state in paths.items():
            new[k]=fit_trace(cache,state,ordinary,.0005)[0][-1] if original else update.fit(cache,state,ordinary,obj)
            if teaching is not None:
                new[k|(1<<(t-4))]=(fit_trace(cache,state,teaching,.0005)[0][-1] if original
                                    else update.fit(cache,state,ordinary,obj,teaching))
        paths=new
        if t>=5:
            frames.append(est.snapshot(paths,cache))
        if t<7:
            post[order[t]]=cache.predict(paths[0],test)[0]
    return active,counts,paths,frames,post


@torch.no_grad()
def predict(cache,states,affine,idx):
    answers=[]
    b,s,c=affine
    for start in range(0,len(idx),512):
        z=torch.cat([est.score(cache,v,idx[start:start+512]) for v in states]).cpu().numpy()
        assert np.isfinite(z).all()
        shift=z[1]+b
        fitted=z[1]*s+c
        corrected=z[7]-(fitted-z[1])
        answers.append(np.vstack([z,shift,fitted,corrected])>0)
    return np.concatenate(answers,1)


def run(cache,c,j,plans,targets,checks,fresh,pairs,cond,save):
    active,counts,paths,frames,post=sequence(cache,c,j,plans,targets,cond==0)
    order=cache.order[j]
    probes=[(plans[t][1][0],checks[t]) for t in order]
    pairids=[pairs[int(cache.rr[plans[t][0][0][0],5])] for t in order[-2:]]
    legacy,info=tr.decide(cache,paths,probes)
    writable,details=est.decide(cache,frames,probes,pairids,legacy)
    states=(paths[0],m.cat(writable))
    old=np.concatenate([q[2] for q in plans])
    final=predict(cache,states,details['affine'],old)
    transfer=predict(cache,states,details['affine'],fresh.flatten()).reshape(len(ARMS),len(fresh),-1)
    seen=[]
    for t,plan in enumerate(plans):
        if t==order[-1]:
            seen.append(final[:,cache.rr[old,1]==t])
        else:
            seen.append(np.tile(post[t],(len(ARMS),1)))
    if not counts.any():
        for a in (final,transfer):
            assert (a[1:]==a[1]).all()
    stored=save and bool(details['weights'][1].max()>0)
    if stored or j==0:
        torch.save((torch.as_tensor(active),*(v.cpu().clone() for v in states[1])),HERE/f'w{cond}_{c}_{j}.pt')
    return dict(counts=counts,final=final,post=np.concatenate(seen,1),transfer=transfer,
                stored=np.asarray(stored or j==0),old_keep=info['keep'],**details),stored


def main(job=169,twice=False):
    start=time.time()
    cache,groups,plans=setup()
    pairs,fresh,bad=inputs(cache,plans,job,twice)
    for c,group in enumerate(groups):
        targets=[Censored(q[0]) for q in group]
        checks=[Censored(q[2]) for q in group]
        final=[]
        for cond in range(2):
            values=[]
            save=True
            for j in range(64):
                pack,stored=run(cache,c,j,plans[c],targets,checks,fresh,pairs,cond,save)
                values.append(pack)
                save=save and not stored
                if j%16==15:
                    print('progress',c,cond,j+1,round(time.time()-start,1),flush=True)
            final.append({k:np.stack([v[k] for v in values]) for k in values[0]})
        write_group(c,order=cache.order,**{k:np.stack([v[k] for v in final]) for k in final[0]})
    done(start,train_gt=False,arms=ARMS,streams=128,inputs=job,mismatch=bad.tolist())


if __name__=='__main__':
    main()
