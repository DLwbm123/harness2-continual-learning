"""Check two measurement layouts. Never change the primary record."""
from private import job,output,OUT,PUB,evalflags,segments
from fresh import FRESH,OTHER
import numpy as np


def main():
    info=job(165)
    assert not info['train_gt'] and job(164)['sealed']<info['sealed']
    for n,a,b,v,h in info['old']:
        assert max(a,b)<n*.002 and abs(v-h)<=a+b
    tests=[]
    for label,jobid,folder in [('one',159,FRESH),('two',162,OTHER)]:
        with np.load(OUT/str(jobid)/'base.npz') as x:
            rr=x['rows']
        tests.append((label,jobid,rr,segments(folder)))
    for c in range(2):
        z=output(165,c)
        out={}
        for key,source,rr,new in tests:
            ref=output(159 if source==159 else 163,c)['transfer']
            assert z[key].shape==ref.shape and z[key].dtype==bool
            out[key]=evalflags(z[key],rr,new)
            out[key+'_flip']=(z[key]!=ref).mean((0,2))
        np.savez_compressed(PUB/f'batch{c}.npz',**out)


if __name__=='__main__':
    main()
