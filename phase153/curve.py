"""Private scorer for P0. Both arms must be closed before opening the old outcomes."""
import numpy as np
from private import oldpos,truths,OUT,read,job,output,diagnostics,PUB


def main():
    assert not job(153)['train_gt'] and job(154)['train_gt'] and not job(154)['probe_gt']
    assert job(153)['sealed']<read(OUT/'154'/'budget.json')['start']
    old=truths()
    trace=[];summary=[]
    for c,group in enumerate(old):
        rr=oldpos(c)
        jobs=[output(k,c) for k in (153,154)]
        assert np.array_equal(jobs[0]['margin'][:,0],jobs[1]['margin'][:,0])
        margin=np.stack([z['margin'] for z in jobs])
        trace.append(np.stack([z['trace'] for z in jobs]))
        by_task=[]
        for t,task in enumerate(group):
            pos=rr[rr[:,1]==t]
            assert np.array_equal(pos[:,2:5],[[d+24,u,f] for d,y in enumerate(task) for u,f in np.ndindex(y.shape)])
            by_task.append(diagnostics(margin[...,rr[:,1]==t],task))
        summary.append(np.stack(by_task,axis=1))
    PUB.mkdir(exist_ok=True)
    np.savez_compressed(PUB/'adapt.npz',measures=np.stack(summary),trace=np.stack(trace),
                        rates=jobs[0]['rates'])


if __name__=='__main__':
    main()
