"""Descriptive decisions, never used to fit later models or select checkpoints."""
import json
import numpy as np
from compare import PUB


def early():
    with np.load(PUB/'adapt.npz') as x:
        z=x['measures'][:,0].reshape(16,2,4,15)
        obj=x['trace'][:,0].reshape(16,2,4,4)
    acc=100*z[...,10]/z[...,14]
    out={}
    for i,name in enumerate(['original','smaller']):
        score=acc[:,i]
        policies={'fixed_one':np.ones(16,int),'fixed_three':np.full(16,3),
                  'hindsight':score.argmax(-1)}
        for j,method in enumerate(['training','brier','hard','prob_hard']):
            policies[method]=obj[:,i,:,j].argmin(-1)
        out[name]={}
        for k,ids in policies.items():
            chosen=score[np.arange(len(ids)),ids]
            out[name][k]=dict(accuracy=float(chosen.mean()),steps=np.bincount(ids,minlength=4).tolist(),
                              worse_than_zero=int((chosen<score[:,0]).sum()),
                              above_zero=int((chosen>score[:,0]).sum()))
    return out


def timing():
    with np.load(PUB/'timing.npz') as x:
        s,t=np.where(x['keep']>=0)
        keep=x['keep'][s,t]
        vals=x['metrics'][s,:,1+t*2+keep]
        joint=x['metrics'][(x['keep']>=0).any(1),:,-1]
        results={}
        for group,q in [('selected',vals),('joint',joint)]:
            group_out={}
            for index,when in enumerate(['early','late','compressed']):
                weak=q[:,index,3]
                target=q[:,index,0]
                sign=lambda a:1+(a>1.e-10).astype(int)-(a< -1.e-10).astype(int)
                table=np.zeros((3,3),int)
                np.add.at(table,(sign(weak),sign(target)),1)
                group_out[when]=table.tolist()
            results[group]=group_out
    return results


def conditional(x,accept):
    # Each value is an operation-balanced average within one path.
    result={}
    for title,keep in [('all',np.ones(len(x),bool)),('accepted',accept),('rejected',~accept)]:
        a=x[keep]
        result[title]=dict(count=len(a),better=int((a>1.e-10).sum()),worse=int((a< -1.e-10).sum()),
                           same=int((np.abs(a)<=1.e-10).sum()),average=float(a.mean()) if len(a) else None)
    return result


def gates():
    stats={}
    for c in range(2):
        with np.load(PUB/f'support{c}.npz',allow_pickle=False) as z:
            active=z['counts'].any(1)
            rate=z['transfer'].mean((2,3))*100
            for k,col,gate in [('whole',4,0),('spectral',7,2)]:
                margin=rate[active,col]-rate[active,3]
                ok=z['keep'][active,gate]
                stats[f'group{c}_{k}']=conditional(margin,ok)
    return stats


def main():
    out={'earliest_tie_step':early(),'weak_by_transfer':timing()}
    print(out)
    if (PUB/'support1.npz').exists():
        out['gate']=gates()
        print(out['gate'])
    (PUB/'decisions.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
