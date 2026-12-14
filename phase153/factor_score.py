"""Evaluate the zero-matrix factorization control at the recorded positions."""
import numpy as np
from private import job,output,PRIOR,PUB,transferpos,segments,evalflags


def main():
    assert not job(161)['train_gt']
    records=[]
    for c in range(2):
        z=output(161,c)
        old=output(155,c)
        assert all(np.array_equal(z[k],old[k]) for k in ['width','j','keep'])
        assert z['init'].max()<1.e-5
        assert np.array_equal(z['pred'][:,0],old['pred'][:,0,0])
        records.append(z)
    get=lambda k:np.concatenate([z[k] for z in records])
    pos=transferpos()
    hard=np.concatenate([np.unpackbits(rec['pred'],count=len(pos),axis=-1,
                                       bitorder='little') for rec in records]).astype(bool)
    ok=evalflags(hard,pos,segments(PRIOR)).mean((-1,-2))
    probe=get('probe').mean(1)
    with np.load(PUB/'timing.npz') as z:
        assert np.array_equal(z['keep'],get('keep'))
        assert np.allclose(z['new'][:,0,0].mean(-1),ok[:,0])
    np.savez_compressed(PUB/'factor.npz',init=get('init'),impact=get('impact'),
                        weak=probe[:,:1]-probe,change=ok-ok[:,:1])


if __name__=='__main__':
    main()
