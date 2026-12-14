"""Local only. Reconstruct weak adaptation targets after predictions are locked."""
from collections import defaultdict
import json
import numpy as np
from audit_blind import RUN,OUT,PUB,read,job


def main():
    assert not job(153)['train_gt'] and job(154)['train_gt'] and not job(158)['train_gt']
    tr=read(RUN/'phase131'/'train_signals.json')
    sub=np.asarray(tr['idx'])[:,2]<8
    idx,b,q,g=(np.asarray(tr[k])[sub] for k in ['idx','b','q','g'])
    with np.load(OUT/'train.npz') as z:
        assert np.array_equal(idx,z['rows'][:,:5])
        truth=z['events']
    fields=defaultdict(list)
    for i,(c,t,d,u,j) in enumerate(idx):
        fields[c,t,d,j].append(i)
    by=np.zeros((2,8,17))
    for (c,t,d,j),ix in fields.items():
        assert np.array_equal(idx[ix,3],np.arange(len(ix))) and truth[ix].sum()==1
        p=q[ix].clip(.01,.99)
        evidence=np.sqrt(b[ix]*p*np.cumprod(np.r_[1.,1.-p[:-1]]))
        mass=evidence/evidence.sum()
        target=truth[ix].argmax()
        guess=mass.argmax()
        weak_time=mass@np.arange(len(ix))
        risk=np.cumsum(mass[::-1])[::-1]
        assert np.isclose(risk.sum(),weak_time+1.)
        by[c,t]+=[1,len(ix),target==0,mass[0],guess==0,target>0 and guess==0,
                   target==0 and guess>0,guess==target,guess<target,guess>target,
                   target+1.,risk.sum(),mass[target],float((risk[target+1:]).sum()),
                   int(g[ix[0]]==0),int(g[ix[0]]==0 and target>0 and guess==0),
                   int(target>0 and mass[0]>.8)]
    names=['fields','rows','gt_first','mass_first','top_first','premature_first',
           'missed_first','correct','earlier','later','gt_risk','weak_risk','true_mass',
           'post_event_risk','all_no','all_no_wrong_first','overconfident_first']
    assert (by[...,7:10].sum(2)==by[...,0]).all()
    result={'columns':names,'per_task':by.tolist(),'aggregate':dict(zip(names,by.sum((0,1)).tolist()))}
    print(result['aggregate'])
    (PUB/'targets.json').write_text(json.dumps(result,indent=1)+'\n')


if __name__=='__main__':
    main()
