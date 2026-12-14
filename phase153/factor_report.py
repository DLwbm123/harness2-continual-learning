"""Compare otherwise identical intervention points with and without the edit."""
import numpy as np
import json
from compare import PUB


def main():
    with np.load(PUB/'factor.npz') as x,np.load(PUB/'timing.npz') as y:
        keep=y['keep']
        i,e=np.where(keep>=0)
        assert len(i)==247 and keep.shape==(58,8)
        control=np.concatenate([x['change'][:,:,None],x['weak'][:,:,:1],x['impact']],-1)
        edited=y['metrics'][:,0][:,:,[0,3,6,7,8]]
        out={'max_error':float(x['init'].max())}
        for name,rows,ref,act in [('selected',i,1+e,1+2*e+keep[i,e]),
                                  ('joint',np.flatnonzero((keep>=0).any(1)),-1,-1)]:
            part={}
            for typ,data in [('reparam',control[rows,ref]),('real',edited[rows,act])]:
                r=data.mean(0)
                part[typ]=dict(n=len(data),transfer=100*r[0],probe=100*r[1],
                               norm=r[2]**.5,rms=r[3]**.5,flip=100*r[4])
            out[name]=part
        print(out)
    (PUB/'factor.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    main()
