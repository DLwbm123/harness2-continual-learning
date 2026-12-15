"""Evaluate the post-write path without treating repeated orderings as new operations."""
import json
import numpy as np
from report import write_json,PUB,interval
from compare import SIZES


def make(n=181):
    groups=[]
    for g in range(2):
        with np.load(PUB/f's{n}_{g}.npz') as f:
            groups.append({k:f[k] for k in f.files})
    arms=groups[0]['arms'].tolist()
    index=arms.index('P')
    result=[]
    for cond in (0,1):
        curves=[]
        for g,z in enumerate(groups):
            c=z['counts'][cond].any(-1)
            old=z['before'][cond].sum(-1)*100/SIZES
            future=[]
            for t in range(2):
                arrival=z['order'].argsort(1)==6+t
                v=(old[:,t]*arrival[:,None]).sum(0)/arrival.sum(0)
                future.append(v.mean(1))
            raw=np.concatenate([z['pretransfer'][cond],z['transfer'][cond,:,None]],1)
            curves.append((raw,c,future))
        raw=np.concatenate([x[0] for x in curves],0)
        use=np.concatenate([x[1] for x in curves],0)
        gap=np.stack([x[2] for x in curves]).mean(0)
        summary={'eligible':int(use.sum()),'next':gap.tolist(),'arms':arms}
        for layout in (0,1):
            values=raw[:,:,:,layout].mean(-1)*100
            record={}
            for mask,key in [(np.ones_like(use),'all'),(use,'eligible')]:
                panel=values[mask].mean(0)
                differences=panel-panel[:,index:index+1]
                record[key]=[dict(mean=p.mean(-1).tolist(),relative=[interval(a) for a in d])
                              for p,d in zip(panel,differences)]
                if not layout:
                    print('objective',cond,key,arms)
                    print('new differences',np.round(differences.mean(-1),3))
            summary[str(layout)]=record
        print('before arrival',np.round(gap-gap[:,index:index+1],3))
        result.append(summary)
    write_json(PUB/f'stream{n}.json',result)


if __name__=='__main__':
    make()
    make(184)
    make(187)
    make(190)
    make(193)
    make(196)
    make(199)
