"""Anonymous decompositions of final cumulative errors. This is descriptive."""
import json
import numpy as np
from compare import PUB


def main():
    out={}
    names=['accuracy','false_only','miss_only','both','first','fpr','miss','provided','actual']
    for key in ('fresh','old'):
        values=[]
        for c in (0,1):
            with np.load(PUB/f'errors{c}.npz') as z:
                a=z[key].transpose(2,0,1)
                assert (a[1:5].sum(0)==a[0]).all()
                assert (a[10]==a[9]+a[6]-a[7]).all()
                rates=(100*a[1:6]/a[0]).mean(1)
                cnt=a.sum(1)
                field=[cnt[6]/cnt[8],cnt[7]/cnt[9],cnt[10]/(cnt[8]+cnt[9]),cnt[9]/(cnt[8]+cnt[9])]
                values.append(np.vstack([rates,100*np.stack(field)]))
        out[key]=dict(zip(names,np.mean(values,axis=0).tolist()))
        print(key)
        for name,v in out[key].items():
            print(name,np.round(v,3))
    (PUB/'errors.json').write_text(json.dumps(out,indent=1)+'\n')


if __name__=='__main__':
    main()
