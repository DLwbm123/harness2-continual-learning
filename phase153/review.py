"""Load and test each arm in the native model with a common primary layout."""
import sys
import time
from pathlib import Path
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'trial153'))
from shared import ROOT,HERE,m,done
from native import new_model,cleanup
from twice import holdout
from adapter import ExpertDelta,logits,select


@torch.no_grad()
def main():
    start=time.time()
    training=ROOT/'trial167'
    data=ROOT/'trial166'
    assert (training/'exit1').read_text().strip()=='0' and torch.cuda.device_count()==1
    live=new_model()
    f=m.load(data/'f0.pt')
    rr,questions=holdout(data)
    ix=(np.linspace(0,len(rr)//16-1,8,dtype=int)[:,None]*16+np.arange(16)).flatten()
    texts=[questions[i] for i in ix]
    results=[]
    for c in range(2):
        with np.load(training/f'out{c}.npz') as z:
            ref,keep,beta=z['transfer'],z['keep'],z['beta']
        for cond in (0,1):
            selected=np.flatnonzero(keep[cond,:,2]&(beta[cond].max((1,2))>0))
            ids=sorted({0,*selected[:1].tolist()})
            for j in ids:
                active,a0,b0,a1,b1=m.load(training/f'c{cond}_{c}_{j}.pt')
                for k in range(8):
                    expected=ref[cond,j,0,k]
                    a,b=(a0[k+1],b0[k+1]) if k<2 else (a1[k-2],b1[k-2])
                    module=ExpertDelta(rank=a.shape[1]).cuda()
                    module.a.zero_()
                    module.b.zero_()
                    module.a[active]=a
                    module.b[active]=b
                    full=torch.cat([logits(select(f,np.arange(i,min(i+128,len(rr)))),live.head,module)
                                    for i in range(0,len(rr),128)])
                    assert torch.isfinite(full).all()
                    offline=(full[:,0]>full[:,1]).cpu().numpy()
                    _,actual,_=live.collect(texts,module,progress=100000)
                    online=(actual[:,0]>actual[:,1]).cpu().numpy()
                    error=int((online!=expected[ix]).sum())
                    alt=int((offline!=expected).sum())
                    assert error/len(ix)<.02 and alt/len(rr)<.001,(c,cond,j,k,alt,error)
                    results.append(dict(c=c,condition=cond,j=j,k=k,rank=a.shape[1],online=len(ix),
                                        error=error,full=len(rr),different=alt))
                print('checked',c,cond,j,len(results),time.time()-start,flush=True)
    done(start,results=results)
    cleanup()


if __name__=='__main__':
    main()
