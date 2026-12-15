"""Compare predictions with actual post-update outcomes in an operation-balanced hindsight audit."""
import numpy as np
import json
from report import PUB
from compare import SIZES


def concordance(x,y):
    assert x.shape==y.shape
    nonzero=(np.abs(x)>1.e-9)&(np.abs(y)>1.e-9)
    right=(x*y>0)&nonzero
    return dict(all=x.size,comparable=int(nonzero.sum()),agree=int(right.sum()))


def review(n=193):
    zs=[]
    for g in range(2):
        with np.load(PUB/f's{n}_{g}.npz') as f:
            zs.append({k:f[k] for k in ('prediction','policy','counts','transfer','final')})
    outputs=[]
    for t in (0,1):
        x={k:np.concatenate([z[k][t] for z in zs]) for k in zs[0]}
        v=x['prediction']
        mask=x['counts'].any(-1)
        assert mask.sum()==58
        policy=x['policy']
        summaries=[]
        actual=x['final'].sum(-1)/SIZES
        old=actual[:,1:7].mean(-1)
        old=(old-old[:,0:1])*100
        for layout in (0,1):
            new=x['transfer'][:,1:7,layout].mean((-1,-2))
            new=(new-new[:,0:1])*100
            oracle=np.where(old>=-1.e-10,new,-np.inf).max(1)
            item=dict(best_with_old_constraint=float(oracle.mean()),best=float(new.max(1).mean()))
            for i,tag in enumerate(('future','instant')):
                estimated=v[:,1:].mean(1) if i==0 else v[:,0]
                which=policy[:,i]
                chosen=new[np.arange(len(new)),which]
                protected=old[np.arange(len(old)),which]
                item[tag]=dict(select=np.bincount(which[mask],minlength=6).tolist(),
                               old=concordance(estimated[mask,1:,0],old[mask,1:]),
                               new=concordance(estimated[mask,1:,1],new[mask,1:]),
                               achieved=float(chosen.mean()),relative_old=float(protected.mean()),
                               losses=int((protected< -1.e-10).sum()),
                               joint=int(((chosen>1.e-10)&(protected>=-1.e-10)).sum()))
            summaries.append(item)
        outputs.append(summaries)
        print(n,t,'opportunities',round(summaries[0]['best_with_old_constraint'],4))
        for key in ('future','instant'):
            a=summaries[0][key]
            print(key,a['select'],a['new'],a['old'],np.round([a['achieved'],a['relative_old']],3),a['losses'],a['joint'])
    (PUB/f'quality{n}.json').write_text(json.dumps(outputs,indent=1)+'\n')


if __name__=='__main__':
    review()
    review(196)
    review(199)
