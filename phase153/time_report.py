"""Recompute the projection and timing summaries from anonymous aggregates."""
from pathlib import Path
import numpy as np
import json
PUB=Path(__file__).parent/'recorded'


def projection():
    rec=[]
    for c in range(2):
        with np.load(PUB/f'rank{c}.npz',allow_pickle=False) as z:
            rec.append({k:z[k] for k in z.files})
    get=lambda k:np.stack([r[k] for r in rec])
    n=int(get('n').sum()*4)
    out=dict(n=n,ideal_flips=int(get('ideal').sum()),error=get('err').max().item(),
             native_flips=int(get('changed').sum()),prob_mae=get('prob').sum()/n)
    for k in ('new','old'):
        flags=get(k)
        sizes=16 if k=='new' else np.array([32]*5+[24,24,16])
        out[k]=dict(accuracy=(100*flags.sum(-1)/sizes).mean((0,2,3)).tolist(),
                    changed=int((flags[:,0]!=flags[:,1]).sum()),
                    brier=get(k+'_brier').mean((0,2,3)).tolist())
    return out


def stats(x):
    # window-or-direction-weighted descriptives, never independent trials
    avg=x.mean(0)
    avg[:,:6]*=100
    avg[:,6:8]=np.sqrt(avg[:,6:8])
    avg[:,8]*=100
    return dict(count=len(x),rows=avg.tolist(),
                signs=[[int((x[:,i,0]>1.e-10).sum()),int((x[:,i,0]<-1.e-10).sum())] for i in range(3)],
                pos_probe=(x[:,:,3]>1.e-10).sum(0).tolist(),
                reversed_probe=int(((x[:,0,3]>1.e-10)&(x[:,2,3]<-1.e-10)).sum()),
                agreement=int(((x[:,0,3]>1.e-10)&(x[:,2,3]>1.e-10)).sum()))


def main():
    out=dict(projection=projection())
    print(out)
    with np.load(PUB/'timing.npz',allow_pickle=False) as z:
        x=z['metrics']
        keep=z['keep']
        assert x.shape==(58,3,18,9)
        assert np.allclose(x[:,:,0],0,atol=1.e-8)
        select=np.zeros((len(x),16),bool)
        i,e=np.where(keep>=0)
        select[i,e*2+keep[i,e]]=True
        assert select.any(1).sum()==51
        solo=x[:,:,1:17].transpose(0,2,1,3)
        for c,mask in [('pooled',np.ones(len(x),bool)),('first',z['group']==0),('second',z['group']==1)]:
            out[c]=dict(all=stats(solo[mask].reshape(-1,3,9)),selected=stats(solo[select&mask[:,None]]),
                        joint=stats(x[select.any(1)&mask,:,-1]))
            for name,r in out[c].items():
                print(c,name,r['count'],r['pos_probe'],r['reversed_probe'],r['signs'])
                print(np.round(r['rows'],5))
    (PUB/'timing.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    main()
