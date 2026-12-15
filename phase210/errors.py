"""Local post-score audit. Export pooled transition counts only, not the labels or predictions."""
import json
import numpy as np
from report import REC,save
from verified import JOBS,OUT,job,references

PAIRS='UT-P UT-UH UT-T UT-UF AT-P ET-AT ET-IT XT-UT'.split()


def codes(raw,truth):
    index=0
    kinds=[]
    for group in truth:
        tasks=[]
        for y in group:
            end=index+y.size
            z=raw[...,index:end].reshape(*raw.shape[:-1],*y.shape)
            p=np.maximum.accumulate(z,-2)
            bad=p!=y
            first=np.argmax(bad.any(-1),-1)
            at=(np.arange(y.shape[0])==first[...,None])
            extra=(at&(bad&p).any(-1)).any(-1)
            missing=(at&(bad&~p).any(-1)).any(-1)
            both=extra.astype(np.int8)+2*missing
            tasks.append(np.where(both>0,both+3*(first>0),0).astype(np.int8))
            index=end
        kinds.append(np.stack(tasks,-1))
    assert index==raw.shape[-1]
    return np.stack(kinds,-2)


def matrices(tag,indices):
    def count(key):
        a,b=key.split('-')
        cells=tag[:,:,indices[b]]*7+tag[:,:,indices[a]]
        return np.stack([np.bincount(q.ravel(),minlength=49).reshape(7,7) for q in cells])
    return {k:count(k) for k in PAIRS}


def run():
    scored=json.loads((REC/'confirmation.json').read_text())
    assert all((REC/f's{n}_{g}.npz').exists() for n,_,_ in JOBS for g in (0,1))
    refs={k:references(k) for k in ('once','twice')}
    order=list(dict.fromkeys(a for key in PAIRS for a in key.split('-')))
    indices={k:i for i,k in enumerate(order)}
    out={k:np.zeros((2,7,7),np.int64) for k in PAIRS}
    for n,_,alias in JOBS:
        take=[job(n)['arms'].index(k) for k in order]
        for g in (0,1):
            with np.load(OUT/str(n)/f'out{g}.npz') as z:
                raw=z['transfer'][:,:,:,0][:,:,take]
            tags=codes(raw,refs[alias])
            with np.load(REC/f's{n}_{g}.npz') as f:
                assert np.array_equal(tags==0,f['transfer'][:,:,:,0][:,:,take])
            for k,v in matrices(tags,indices).items():
                out[k]+=v
    result=[]
    for i in range(2):
        stats={}
        for k,v in out.items():
            m=v[i]
            assert m.sum()==128*3*960
            gained=m[1:,0]*100/m.sum()
            lost=m[0,1:]*100/m.sum()
            delta=gained-lost
            assert np.isclose(delta.sum(),scored['settings'][i]['pairs'][k]['new']['mean'])
            stats[k]=dict(matrix=m,gained=gained,lost=lost,net=delta,total=delta.sum())
        result.append(stats)
    return result


if __name__=='__main__':
    data=run()
    save('errors.json',data)
    for t,res in enumerate(data):
        for tag,v in res.items():
            print(t,tag,np.round([v['gained'].sum(),v['lost'].sum(),v['total'],*v['net']],4))
