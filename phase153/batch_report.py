"""Recompute paired new-task effects under the diagnostic layout."""
from compare import PUB,include_mean,summarize
import numpy as np
import json


def main():
    out={}
    for tag,src,label,keys in [('one','match','confirmation',['D-M','D-U','D-A','D-C','a-A','d-a']),
                                ('two','support','support',['G-P','S-P','G-S','G-Q','G-a','T-I'])]:
        tables=[]
        diff=[]
        for c in range(2):
            with np.load(PUB/f'batch{c}.npz') as x,np.load(PUB/f'{src}{c}.npz') as z:
                names=z['arms'].tolist()
                r=100*x[tag].mean((0,3))
                if tag=='one':
                    r=include_mean(names,r)
                    names+=['U']
                with np.load(PUB/f'{label}{c}.npz') as base:
                    diff.append(dict(raw_flips=(100*x[tag+'_flip']).tolist(),
                                     changed=(100*(x[tag]!=base['transfer']).mean((0,2,3))).tolist()))
                tables.append(dict(fresh=r))
        stats=summarize(names,tables,keys)
        stats['changes']=diff
        out[tag]=stats
        for k,v in stats['fresh']['diff'].items():
            print(k,np.round([[d['mean']]+d['ci'] for d in v],4).tolist())
    (PUB/'batches.json').write_text(json.dumps(out,indent=1)+'\n')


if __name__=='__main__':
    main()
