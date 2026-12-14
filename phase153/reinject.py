"""No-selection online audit of the exact deployed rank-one and rank-four updates."""
from pathlib import Path
import sys
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'trial153'))
from shared import ROOT,HERE,m,done
from native import new_model,cleanup
from capture import additional
from adapter import ExpertDelta,logits,select


@torch.no_grad()
def main():
    start=time.time()
    training=ROOT/'trial163'
    data=ROOT/'trial162'
    assert (training/'exit1').read_text().strip()=='0' and torch.cuda.device_count()==1
    live=new_model()
    features=m.load(data/'features.pt')
    rr,questions=additional(data)
    ix=(np.linspace(0,len(rr)//16-1,8,dtype=int)[:,None]*16+np.arange(16)).flatten()
    texts=[questions[i] for i in ix]
    results=[]
    for c in range(2):
        with np.load(training/f'out{c}.npz') as z:
            selected=np.flatnonzero(z['keep'][:,2]&(z['beta'].max((1,2))>0))
            ids=sorted({0,*selected[:1].tolist()})
            ref=z['transfer']
        for j in ids:
            active,a0,b0,a1,b1=m.load(training/f'end{c}_{j}.pt')
            for k in range(9):
                a,b=(a0[k],b0[k]) if k<3 else (a1[k-3],b1[k-3])
                module=ExpertDelta(rank=a.shape[1]).cuda()
                module.a.zero_()
                module.b.zero_()
                module.a[active]=a
                module.b[active]=b
                full=torch.cat([logits(select(features,np.arange(i,min(i+128,len(rr)))),live.head,module)
                                for i in range(0,len(rr),128)])
                assert torch.isfinite(full).all()
                offline=(full[:,0]>full[:,1]).cpu().numpy()
                _,actual,_=live.collect(texts,module,progress=100000)
                online=(actual[:,0]>actual[:,1]).cpu().numpy()
                error=int((online!=ref[j,k,ix]).sum())
                alt=int((offline!=ref[j,k]).sum())
                assert error/len(ix)<.02 and alt/len(rr)<.001,(c,j,k,alt,error)
                results.append(dict(c=c,j=j,k=k,rank=a.shape[1],online=len(ix),error=error,
                                    full=len(rr),different=alt))
            print('checked',c,j,len(results),time.time()-start,flush=True)
    done(start,results=results)
    cleanup()


if __name__=='__main__':
    main()
