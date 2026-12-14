"""Public paired analysis for interval supervision and final functional consolidation."""
import json
import numpy as np
from compare import PUB,summarize,old_stats

PAIRS=['G-P','G-I','G-Q','G-K','G-F','G-S','G-a','K-P','S-P','Q-P','F-P','P-I','F-T','I-a','T-I']


def main():
    tables=[]
    diag=[]
    for c in range(2):
        with np.load(PUB/f'support{c}.npz',allow_pickle=False) as z:
            arms=list(z['arms'])
            assert arms==['a','I','T','P','F','K','Q','S','G']
            assert z['transfer'].shape==(64,9,21,32)
            assert z['error'].max()<1.e-8
            for k in ('post','final'):
                with np.load(PUB/f'match{c}.npz') as x:
                    assert np.array_equal(z[k][:,0],x[k][:,11])
            active=z['counts']>0
            assert not z['beta'][~active].any() and np.all((z['beta']>=0)&(z['beta']<=1))
            changed=z['keep'][:,2]
            assert np.array_equal(z['transfer'][~changed,8],z['transfer'][~changed,3])
            assert np.array_equal(z['transfer'][changed,8],z['transfer'][changed,7])
            row=old_stats(z['post'],z['final'],z['order'])
            row['fresh']=z['transfer'].mean((0,3))*100
            tables.append(row)
            curve=z['steps']
            primary=z['transfer'][:,8].astype(int)-z['transfer'][:,3]
            diag.append(dict(frozen=float(100*z['base'].mean()),counts=z['support'].sum(0).tolist(),
                first_curve=(100*curve[...,10]/curve[...,14]).mean(0).tolist(),
                fp_rate=(100*curve[...,0].sum(0)/curve[...,2].sum(0)).tolist(),
                candidates=int(active.any(1).sum()),accepted=z['keep'].sum(0).tolist(),
                active_windows=int(active.sum()),coefficients=int((z['beta']>0).sum()),
                ones=int((z['beta']==1).sum()),retained=int((z['beta'][changed]>0).sum()),
                df=float(z['info'][active.any(1),1].mean()),decomposition_error=float(z['error'].max()),
                n_up=int((primary==1).sum()),n_down=int((primary==-1).sum()),
                changed_dialogues=int((primary!=0).any(0).sum())))
    out=summarize(arms,tables,PAIRS)
    out['detail']=diag
    for k in ('fresh','endpoint','all7_forget','first_forget','middle_forget'):
        print(k,arms,np.round(out[k]['average'],4))
    for code,v in out['fresh']['diff'].items():
        print(code,np.round([[t['mean']]+t['ci'] for t in v],4).tolist())
    print(diag)
    (PUB/'support.json').write_text(json.dumps(out,indent=1)+'\n')


if __name__=='__main__':
    main()
