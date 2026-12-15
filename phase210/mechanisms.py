"""Aggregate the development probes and the preregistered candidate contrasts."""
from report import calculate,display,save,phase,REC
import numpy as np

PAIRS=[tuple(k.split('-')) for k in ['V-O','V-H','V-F','V-T','V-W','V-UV','W-H','W-F','W-T','W-B',
        'W-I','W-L','T-H','W-UW','T-UT','UH-H','Tc-PTc','Wc-PWc','Vc-PVc','UF-UZ','UT-UF','UT-UH','UT-T','UT-H','UT-O']]


def diagnostics(batch):
    d=phase(batch)
    out=[]
    for t in (0,1):
        sel=d['counts'][t,:,0]>0
        m=d['metrics'][t,sel]
        q=d['gate'][t,sel]
        assert np.array_equal(q,(m[:,:,0]>1.e-10)&(m[:,:,1]>=0)&(m[:,:,2]>=0))
        assert np.max(m[:,:,[8,12]])==0
        for k,chosen in enumerate([('V','W'),('UV','UW')]):
            a,b,p=[d['arms'].index(i) for i in (*chosen,'P')]
            for field in ['transfer','final','post','pretransfer','before']:
                x=d[field][t]
                if field in ('pretransfer','before'):
                    x=x.swapaxes(1,2)
                for mask,i in [(d['gate'][t,:,k]>0,b),(d['gate'][t,:,k]==0,p)]:
                    assert np.array_equal(x[mask,a],x[mask,i]),field
        out.append(dict(n=int(sel.sum()),admitted=q.sum(0),positive=(m[:,:,0]>1.e-10).sum(0),
                        first_rejected=(m[:,:,1]<0).sum(0),remaining_rejected=(m[:,:,2]<0).sum(0),
                        means=m.mean(0),peaks=m.max(0),clipped=(m[:,:,[7,11]]>0).sum(0)))
    return out


def summary():
    public=[]
    for c in (0,1):
        with np.load(REC.parents[1]/'runs'/'phase210'/'215'/f'out{c}.npz') as f:
            public.append({k:f[k] for k in ('keys','terms','pers')})
    result={k:np.concatenate([d[k] for d in public]) for k in public[0]}
    np.savez_compressed(REC/'training.npz',**result)


def recompute():
    result=[]
    with np.load(REC/'training.npz') as f:
        for t in (0,1):
            k=f['keys'][:,0]==t
            a=f['terms'][k]
            b=f['pers'][k]
            result.append(dict(paths=int(k.sum()),terms=a.mean(0),pers=b.mean(0),
                                negative=(a[:,:,31]<0).sum(0),max_a=a[:,:,7].max(0)))
    return result


if __name__=='__main__':
    r=calculate([216],PAIRS)
    r['training']=recompute()
    r['diagnostics']=diagnostics(216)
    save('write.json',r)
    display(r)
