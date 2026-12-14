"""Post-hoc numerical replay only. Same training choices, alternative prefill boundaries."""
import sys
from pathlib import Path
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'trial153'))
from shared import ROOT,HERE,setup,done,write_group,fit_trace
from native import new_model,cleanup
from inputs import previous,fresh
from capture import additional
from allowed import Censored
import matched
import update
import material


def frozen(live,questions,keep_features=False):
    parts=[]
    outputs=[]
    for k in range(0,len(questions),512):
        f,z,_=live.collect(questions[k:k+512],progress=100000)
        outputs.append((z[:,0]>z[:,1]).cpu().numpy())
        if keep_features:
            parts.append(f)
    return np.concatenate(outputs),[torch.cat(v) for v in zip(*parts)]


def old_batches(live,cache):
    questions,_=material.material()
    with np.load(HERE/'index.npz') as z:
        assert np.array_equal(z['rows'],cache.rr)
    sel=np.flatnonzero((cache.rr[:,0]>=0)&(cache.rr[:,2]>=24))
    ids=(16*np.unique(sel//16)[:,None]+np.arange(16)).flatten()
    full=frozen(live,[questions[k] for k in ids])[0][np.searchsorted(ids,sel)]
    out=[]
    for c in range(2):
        rr,q=previous(c)
        loc=cache.rr[sel,0]==c
        assert [questions[k] for k in sel[loc]]==q
        separate=np.concatenate([frozen(live,[q[k] for k in np.flatnonzero(rr[:,1]==t)])[0] for t in range(8)])
        with np.load(ROOT/'trial151'/f'out{c}.npz') as old,np.load(ROOT/'trial160'/f'out{c}.npz') as now:
            a=int((full[loc]!=old['old0']).sum())
            b=int((separate!=now['old0']).sum())
            v=int((full[loc]!=separate).sum())
            hist=int((old['old0']!=now['old0']).sum())
        assert max(a,b)<len(q)*.002,(a,b)
        out.append([len(q),a,b,v,hist])
    return out


def shift(live,cache,folder,builder,tag):
    rr,q=builder(folder)
    order=np.roll(np.arange(len(rr)),8)
    inv=np.argsort(order)
    flags,features=frozen(live,[q[k] for k in order],True)
    with np.load(folder/'base.npz') as ref:
        assert np.array_equal(rr,ref['rows'])
        old=ref['margin']>0
    diff=int((flags[inv]!=old).sum())
    idx=np.arange(len(rr))+len(cache.rr)
    rr[:,0]=tag
    cache.rr=np.concatenate([cache.rr,rr])
    for name,v in zip(('main','skip','ids','z'),features):
        setattr(cache,name,torch.cat([getattr(cache,name),v[inv]]))
    cache.active=None
    return idx,diff


def main():
    start=time.time()
    assert torch.cuda.device_count()==1 and (ROOT/'trial164'/'exit1').read_text().strip()=='0'
    assert not any((HERE/p).exists() for p in ['events.npz','train.npz','labels.json','local_ids.json'])
    live=new_model()
    cache,groups,plans=setup()
    normal=cache.train
    old=old_batches(live,cache)
    print('old',old,round(time.time()-start,1),flush=True)
    first,f1=shift(live,cache,ROOT/'trial159',fresh,-5)
    second,f2=shift(live,cache,ROOT/'trial162',additional,-6)
    print('shift',f1,f2,round(time.time()-start,1),flush=True)
    for c,group in enumerate(groups):
        tests=[]
        with np.load(ROOT/'trial156'/f'out{c}.npz') as prev:
            for arms,prefix in [(matched.STD,'orig_'),(matched.SMALL,'small_')]:
                cache.train=normal if arms==matched.STD else lambda x,y:fit_trace(cache,x,y,.0005)[0][-1]
                anchors={k:prev[prefix+k] for k in ('take','post','final')}
                values=[]
                for j in range(64):
                    r=matched.run(cache,plans[c],c,j,arms,first)
                    assert all(np.array_equal(x[j],r[k]) for k,x in anchors.items())
                    values.append(r['transfer'])
                tests.append(np.stack(values))
                print('check',c,len(arms),round(time.time()-start,1),flush=True)
        cache.train=normal
        targets=[Censored(q[0]) for q in group]
        probes=[Censored(q[2]) for q in group]
        extra=[]
        with np.load(ROOT/'trial163'/f'out{c}.npz') as prev:
            anchors={k:prev[k] for k in ('keep','post','final')}
            for j in range(64):
                r=update.run(cache,c,j,plans[c],targets,probes,second,False)
                assert all(np.array_equal(x[j],r[k]) for k,x in anchors.items())
                extra.append(r['transfer'])
        write_group(c,one=np.concatenate(tests,1),two=np.stack(extra))
        print('group',c,round(time.time()-start,1),flush=True)
    done(start,old=old,base_flips=[f1,f2],train_gt=False)
    cleanup()


if __name__=='__main__':
    main()
