"""Public task-level recomputation. Columns for pooled errors are field-turn weighted."""
import json
from pathlib import Path
import numpy as np
PUB=Path(__file__).parent/'recorded'


def summarize(rec,trace):
    pooled=rec.sum(axis=0)
    fp,fn,neg,pos,state,yes,margin,brier,cdf,dis,correct,soft,early,late,n=pooled.T
    total=pos+neg
    tr=trace.mean(axis=0)
    return dict(accuracy=(100*rec[...,10]/rec[...,14]).mean(0),
                soft_accuracy=(100*rec[...,11]/rec[...,14]).mean(0),
                false_positive=100*fp/neg,miss=100*fn/pos,
                positive=100*state/total,yes=100*yes/total,margin=margin/total,
                cumulative_brier=brier/total,mismatch=100*dis/total,
                first_error=early,later_error=late,correct=correct,
                fit_loss=tr[:,0],weak_brier=tr[:,1],weak_hard_error=100*tr[:,2],
                weak_cdf_error=100*tr[:,3])


def main():
    with np.load(PUB/'adapt.npz',allow_pickle=False) as z:
        x=z['measures']
        trace=z['trace']
        assert x.shape==(2,2,8,2,4,15) and trace.shape==(2,2,8,2,4,4)
        assert (x[...,10]+x[...,12]+x[...,13]==x[...,14]).all()
        assert np.allclose(z['rates'],[.002,.0005])
        assert np.allclose(x[:,0,:,:,0,:],x[:,1,:,:,0,:])
    result={}
    for a,name in enumerate(('weak','gt')):
        for r,rate in enumerate(('standard','smaller')):
            k=name+'_'+rate
            u=x[:,a,:,r]
            v=trace[:,a,:,r]
            result[k]={}
            for j,cohort in enumerate(('first','replication','both')):
                m=u[j] if j<2 else u.reshape(16,4,15)
                b=v[j] if j<2 else v.reshape(16,4,4)
                d=summarize(m,b)
                result[k][cohort]={key:val.tolist() for key,val in d.items()}
                if j==2:
                    print(k,{key:np.round(d[key],4).tolist() for key in
                             ('accuracy','soft_accuracy','false_positive','miss','fit_loss','weak_brier',
                              'weak_hard_error','margin','first_error','later_error')})
    (PUB/'steps.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
