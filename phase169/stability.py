"""Size of actual factor edits before, and decision-row drift after, further optimization."""
import json
import numpy as np
from pathlib import Path
PUB=Path(__file__).resolve().parent/'recorded'


def summary(n=181):
    data=[]
    for group in (0,1):
        with np.load(PUB/f's{n}_{group}.npz') as z:
            data.append({k:z[k] for k in ('counts','norms','extent','arms')})
    full=[]
    for t in (0,1):
        x={k:np.concatenate([v[k][t] for v in data],0) for k in ('counts','norms','extent')}
        valid=x['counts'][:,0]>0
        mat=x['norms'][valid]
        sizes=x['extent'][valid,:,1:]
        start=sizes[:,0]
        shifts=np.divide(sizes[:,2],start,out=np.full_like(start,np.nan),where=start>1.e-7)
        full.append(dict(factors=data[0]['arms'][3:-2].tolist(),write_error=float(mat[...,0].max()),
                         relative_change=np.quantile(mat[...,1],[.5,.9,.95,1],axis=0).tolist(),
                         count_above_one=int((mat[...,1]>1).any(-1).sum()),eligible=int(valid.sum()),
                         extent=data[0]['arms'][2:-2].tolist(),peak=sizes.max(0).tolist(),
                         motion=np.nanmedian(shifts,axis=0).tolist()))
    (PUB/f'stability{n}.json').write_text(json.dumps(full,indent=1)+'\n')


if __name__=='__main__':
    summary()
