"""Reload selected expert states on the actual model without demonstrations or test answers."""
import sys
import json
import time
from pathlib import Path
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'trial153'))
from shared import ROOT,HERE,done,m
from native import new_model,cleanup
from capture import questions
from adapter import ExpertDelta,logits,select


@torch.no_grad()
def main(trial=170,extra=False):
    start=time.time()
    if extra:
        from exact import logits as replay
    else:
        replay=logits
    training=ROOT/f'trial{trial}'
    assert (training/'exit1').read_text().strip()=='0' and torch.cuda.device_count()==1
    record=json.loads((training/'complete.json').read_text())
    assert record['train_gt'] is False
    data=ROOT/('trial'+str(record['inputs']))
    rr,q=questions(data)
    ix=(np.linspace(0,len(rr)//16-1,8,dtype=int)[:,None]*16+np.arange(16)).flatten()
    live=new_model()
    f=m.load(data/'primary.pt')
    results=[]
    shifted=[]
    for c in (0,1):
        with np.load(training/f'out{c}.npz') as z:
            stored=z['stored']
            if 'offset_slots' in record:
                corrections=z['offsets']
                affine=z['affine']
            frames=[('w',z['transfer'])]
            if 'pretransfer' in z:
                frames.append(('early',z['pretransfer'][:,:,0]))
        for cond,j in np.argwhere(stored).tolist():
            for stem,values in frames:
                pkg=m.load(training/f'{stem}{cond}_{c}_{j}.pt')
                active,a,b=pkg[:3]
                offset=record.get('index',1)
                slots=record.get('slots',list(range(offset,offset+len(a))))
                assert len(slots)==len(a)
                for i,k in enumerate(slots):
                    expected=values[cond,j,k,0]
                    module=ExpertDelta(rank=a.shape[2]).cuda()
                    module.a.zero_()
                    module.b.zero_()
                    module.a[active]=a[i]
                    module.b[active]=b[i]
                    out=torch.cat([replay(select(f,np.arange(h,min(h+128,len(rr)))),live.head,module)
                                   for h in range(0,len(rr),128)])
                    _,actual,_=live.collect([q[u] for u in ix],module,progress=100000)
                    assert torch.isfinite(out).all() and torch.isfinite(actual).all()
                    offline=(out[:,0]>out[:,1]).cpu().numpy()
                    online=(actual[:,0]>actual[:,1]).cpu().numpy()
                    error=int((online!=expected[ix]).sum())
                    alt=int((offline!=expected).sum())
                    assert error/len(ix)<.02 and alt/len(rr)<.001,(c,cond,j,k,error,alt)
                    if 'offset_slots' in record:
                        step=0 if stem=='early' else 2
                        extra_slots=[7,*record['offset_slots']]
                        bias=[affine[cond,j,step,2],*corrections[cond,j,step]]
                        assert len(extra_slots)==len(bias)==len(record['arms'])-11
                        for position,(slot,shift) in enumerate(zip(extra_slots,bias),11):
                            if slot!=k:
                                continue
                            target=values[cond,j,position,0]
                            cached=(out[:,0]-out[:,1]).double().cpu().numpy()>shift
                            deployed=(actual[:,0]-actual[:,1]).double().cpu().numpy()>shift
                            different=int((cached!=target).sum())
                            live_bad=int((deployed!=target[ix]).sum())
                            assert different/len(rr)<.001 and live_bad/len(ix)<.02
                            shifted.append(dict(c=c,condition=cond,j=j,k=position,stage=stem,
                                                online=len(ix),error=live_bad,full=len(rr),different=different))
                    results.append(dict(c=c,condition=cond,j=j,k=k,stage=stem,rank=a.shape[2],online=len(ix),error=error,
                                        full=len(rr),different=alt))
            print('checked',c,cond,j,len(results),round(time.time()-start,1),flush=True)
    assert len(results)>0
    done(start,train_gt=False,source=trial,results=results,shifted=shifted)
    cleanup()


if __name__=='__main__':
    main()
