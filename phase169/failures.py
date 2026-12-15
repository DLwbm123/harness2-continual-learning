"""After all seals and scores, aggregate first errors in complete-dialogue changes only."""
import numpy as np
import json
from audit import read_group,segments,truths,OUT,PUB,job


def category(z,y):
    p=np.maximum.accumulate(z,axis=-2)
    bad=p!=y
    index=bad.any(-1).argmax(axis=-1)
    one=np.eye(y.shape[0],dtype=bool)[index]
    fp=(one&(bad&p).any(-1)).any(-1)
    fn=(one&(bad&~p).any(-1)).any(-1)
    return (np.int32(index>0)*3+fp+2*fn)*bad.any((-1,-2))


def count(raw,truth,a,b):
    result=np.zeros((2,7,7),dtype=int)
    s=0
    for block in truth:
        for y in block:
            e=s+y.size
            x=raw[:,:,[a,b],s:e].reshape(2,64,2,*y.shape)
            tag=category(x,y)
            for t in (0,1):
                cells=np.bincount(tag[t,:,0]*7+tag[t,:,1],minlength=49)
                result[t]+=cells.reshape(7,7)
            s=e
    assert s==raw.shape[-1]
    return result


def tabulate(n,name,keys):
    arms=job(n)['arms']
    assert (PUB/f's{n}.json').is_file()
    new=segments(OUT/name)
    old=truths()
    results={}
    for arm in keys:
        for source in ['transfer','old']:
            pair=[]
            for g in (0,1):
                x=read_group(n,g)
                data,truth=(x['transfer'][:,:,:,0],new) if source=='transfer' else (x['final'],old[g])
                cm=count(data,truth,arms.index('P'),arms.index(arm))
                with np.load(PUB/f's{n}_{g}.npz') as z:
                    flags=z['transfer'][:,:,:,0] if source=='transfer' else z['final']
                    assert np.array_equal(cm[:,0].sum(-1),flags[:,:,1].sum((1,2,3)))
                    assert np.array_equal(cm[:,:,0].sum(-1),flags[:,:,arms.index(arm)].sum((1,2,3)))
                pair.append(cm)
            both=np.stack(pair)
            results[arm+'_'+source]=both.tolist()
            allcm=both.sum(0)
            print(n,arm,source,'fixed',allcm[:,1:,0].tolist(),'lost',allcm[:,0,1:].tolist())
    (PUB/f'errors{n}.json').write_text(json.dumps(results,separators=(',',':'))+'\n')


if __name__=='__main__':
    tabulate(174,'replica',['D','F'])
    tabulate(178,'lift',['D','L'])
    tabulate(181,'stream',['D','F'])
