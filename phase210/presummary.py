"""Training-only probes and assignment verification; no real reference states."""
import numpy as np
from report import REC,save


def archive(n=221):
    jobs=[]
    for c in (0,1):
        with np.load(REC.parents[1]/'runs'/'phase210'/str(n)/f'out{c}.npz') as f:
            jobs.append({k:f[k] for k in f.files})
    data={k:np.stack([g[k] for g in jobs]) for k in jobs[0]}
    np.savez_compressed(REC/'opportunities.npz',**data)


def calculate():
    with np.load(REC/'opportunities.npz') as f:
        schedule=f['schedule']
        assert (schedule[:,0]==schedule[:,1]).all()
        assert np.array_equal(schedule[:,0].sum((0,1)),[92,143,92,143,92,143])
        assert (f['cost'][:,:,:,-3:]==2).all()
        assert (f['cost'][:,:,:,:4]==f['cost'][:,:,:,:1]).all()
        assert (f['cost'][:,:,:,4:6].sum(2)==f['cost'][:,:,:,:1].sum(2)).all()
        results=[]
        for t in (0,1):
            a=f['selection'][:,t].reshape(-1,3)
            watch=f['watch'][:,t].reshape(128,3,10,5)
            profile=(watch-watch[:,:,:1]).mean(0)
            change=(a[:,1]!=a[:,2])
            lower=f['weak'][:,t,:,0]
            results.append(dict(mean=profile,changed=int(change.sum()),fallback=int((lower==0).sum()),
                 active=(schedule[0,t]>0).sum(0)+(schedule[1,t]>0).sum(0),
                 clipping=(f['checks'][:,t,:,:,2]>0).sum((0,1)),
                 changed_subset=(watch[change,:,8]-watch[change,:,9]).mean(0) if change.any() else []))
    return results


if __name__=='__main__':
    save('opportunities.json',calculate())
