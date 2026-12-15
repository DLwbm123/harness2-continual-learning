"""Supplementary within-path checks using only the fixed seed that has training probes."""
import numpy as np
from report import REC,combine,arrays,save
from confirmation_report import TRIALS

INDEX=['P','UT','JT','QT','RT','MT','NT','AT','ET','IT']


def midrank(x):
    dif=x[:,None]-x[None,:]
    return (dif>0).sum(1)+.5*(dif==0).sum(1)


def relationship(x,y,scope):
    pos=x>0
    negative=x<0
    differs=np.abs(y)>1.e-10
    usable=(x!=0)&differs
    agreement=(x*y)>0
    def mean(m):
        return y[m].mean() if m.any() else None
    def rate(m):
        return (y[m]>1.e-10).mean() if m.any() else None
    rx,ry=midrank(x),midrank(np.round(y,10))
    rho=np.corrcoef(rx,ry)[0,1] if rx.std()>0 and ry.std()>0 else None
    return dict(n=len(y),positive=int(pos.sum()),negative=int(negative.sum()),
                usable=int(usable.sum()),correct=int((agreement&usable).sum()),
                positive_mean=mean(pos),negative_mean=mean(negative),
                positive_win=rate(pos),negative_win=rate(negative),rho=rho,
                effect_over_128=(y*pos).sum()/scope,actual_tie=int((~differs).sum()))


def outcomes(table,watch,a,b,mask):
    raw,old=[u-v for u,v in zip(table[a],table[b])]
    delta=raw[:,-1,0].mean(-1)
    eligible=(old[:,0]>=-1.e-10)&(delta>1.e-10)&mask
    result=dict(n=int(mask.sum()),effect=delta[mask].mean(),
                maximum_at_old_floor=delta[eligible].sum()/128,
                usable_ideal=int(eligible.sum()),total_effect=delta[mask].sum()/128,
                selected_old=old[mask,0].sum()/128,selected_source=old[mask,1].sum()/128)
    pred=watch[mask,:,INDEX.index(a)]-watch[mask,:,INDEX.index(b)]
    values={'transfer':delta[mask],'old':old[mask,0],'source':old[mask,1]}
    for tag,i,sign in [('contrast',1,1),('natural',3,-1)]:
        result[tag]=[{k:relationship(sign*s,y,128) for k,y in values.items()} for s in pred[:,:,i].T]
    return result


def run():
    d=combine(TRIALS[0])
    with np.load(REC/'opportunities.npz') as f:
        watch=np.concatenate(f['watch'],axis=1)
        assert np.array_equal(np.concatenate(f['selection'],axis=1),d['selection'])
        assert np.array_equal(np.concatenate(f['schedule'],axis=1),d['schedule'])
    assert watch.shape==(2,128,3,10,5)
    out=[]
    for t in range(2):
        scores=arrays(d,t)
        sel=d['selection'][t]
        result={}
        masks=[d['schedule'][t,:,0]>0,np.ones(128,bool),sel[:,1]!=sel[:,0],sel[:,1]!=sel[:,2]]
        for key,scope in zip(('UT-P','AT-P','ET-AT','ET-IT'),masks):
            a,b=key.split('-')
            info=outcomes(scores,watch[t],a,b,scope)
            assert np.allclose(info['total_effect'],(scores[a][0]-scores[b][0])[:,-1,0].mean())
            result[key]=info
        out.append(result)
    return out


if __name__=='__main__':
    data=run()
    save('signals.json',data)
    for t,res in enumerate(data):
        for name,v in res.items():
            print(t,name,v['n'],round(v['total_effect'],4),round(v['maximum_at_old_floor'],4))
            for tag in ('contrast','natural'):
                r=v[tag][0]['transfer']
                print(tag,r['correct'],r['usable'],r['rho'],round(r['effect_over_128'],4))
