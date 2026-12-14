"""Isolate the very first task. Never send evaluation annotations to the worker."""
import numpy as np
import time
import torch
from shared import HERE,ROOT,setup,done,write_group,fit_trace,probe_metrics,margins,true_fit,m

RATES=(.002,.0005)


def main():
    start=time.time()
    supervised=HERE.name=='trial154'
    assert supervised==(HERE/'train.npz').is_file()
    if supervised:
        assert (ROOT/'trial153'/'exit1').read_text().strip()=='0'
        with np.load(HERE/'train.npz',allow_pickle=False) as f:
            assert set(f)=={'rows','events'}
            rows,events=f['rows'],f['events']
        assert set(rows[:,2])==set(range(8)) and len(np.unique(rows[:,:3],axis=0))==128
    cache,groups,all_plans=setup()
    for c,plans in enumerate(all_plans):
        all_scores=[]
        all_curves=[]
        for t,(normal,(check,probe),test) in enumerate(plans):
            fit=groups[c][t][0]
            active=cache.choose(normal[0])
            assert len(active)==8 and not np.intersect1d(normal[0],test).size
            target=true_fit(normal,fit,rows,events) if supervised else normal
            scores=[];curves=[]
            for lr in RATES:
                states,losses=fit_trace(cache,m.initial(),target,lr)
                both=m.cat(states)
                prob=margins(cache,both,check,native=False)
                scores.append(margins(cache,both,test))
                curves.append(np.c_[losses,probe_metrics(prob,probe)])
            all_scores.append(np.stack(scores))
            all_curves.append(np.stack(curves))
            print('position',c,t,'seconds',round(time.time()-start,2),flush=True)
        z=np.concatenate(all_scores,axis=2)
        assert np.array_equal(z[0,0],z[1,0])
        write_group(c,margin=z,trace=np.stack(all_curves),rates=np.array(RATES))
    done(start,train_gt=supervised,adaptation_dialogues=128,probe_gt=False)


if __name__=='__main__':
    main()
