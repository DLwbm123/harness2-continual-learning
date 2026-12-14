"""Prepare first-order training signals only. No evaluator prompts are run here."""
from pathlib import Path
import time
import sys
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'trial153'))
from shared import HERE,ROOT,done
from native import Weights,new_model,Middle,cleanup
from reverse import Trace,norm_vjp
import material


def validate(live,mid,questions,d,scale,base):
    # Fixed training rows. Perturb the gradient and an independent, equal-norm random direction.
    rng=torch.Generator(device='cuda').manual_seed(153001)
    other=torch.randn(d.shape,generator=rng,device='cuda')
    v=torch.cat([d[:64],other[64:]])
    v=.004*scale[:,None]*v/v.norm(dim=1,keepdim=True)
    pred=(v*d).sum(1)
    def forward(direction):
        rows=iter(direction.split(16))
        mid.delta=lambda *args:next(rows)
        mid.clear()
        y=live.collect(questions,progress=100000)[1]
        assert next(rows,None) is None
        mid.delta=None
        return y[:,0]-y[:,1]
    zero=forward(0*v)
    changed=int(((zero>0)!=(base>0)).sum())
    assert changed<3
    actual=(forward(v)-forward(-v))*.5
    corr=torch.corrcoef(torch.stack([pred,actual]))[0,1]
    result=dict(positions=len(pred),base_flips=changed,correlation=float(corr),
                moved=int((actual.abs()>0).sum()),aligned_positive=int((actual[:64]>0).sum()),
                aligned_mean=float(actual[:64].mean()),expected=float(pred[:64].mean()),
                random_mean=float(actual[64:].abs().mean()))
    assert torch.isfinite(corr) and corr>0 and result['aligned_positive']>=40,result
    return result


def main():
    started=time.time()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(3)
    assert torch.cuda.device_count()==1
    assert not any((HERE/k).exists() for k in ('labels.json','events.npz','local_ids.json','train.npz'))
    questions,info=material.material()
    with np.load(HERE/'index.npz') as x,np.load(ROOT/'trial150'/'index.npz') as y:
        for k in ('rows','history','order'):
            assert np.array_equal(x[k],y[k])
        r=x['rows']
    idx=np.flatnonzero((r[:,0]==-4)|((r[:,0]>=0)&((r[:,2]<8)|((r[:,2]>=16)&(r[:,2]<24)))))
    print('rows',len(idx),flush=True)
    live=new_model()
    weights=Weights()
    mid=Middle(live,weights)
    taps=[Trace(live,i) for i in range(24,48)]
    feats=[]; logits=[]
    for a in range(0,len(idx),256):
        f,z,_=live.collect([questions[k] for k in idx[a:a+256]],progress=100000)
        feats.append(f)
        logits.append(z)
        print('collect',a+len(z),time.time()-started,flush=True)
    for t in taps:
        t.close()
    m,h,ids,z=[torch.cat(q) for q in zip(*feats)]
    midids,midz=[torch.cat(q) for q in zip(*mid.features)]
    margin=torch.cat(logits)
    margin=margin[:,0]-margin[:,1]
    u,head=live.head
    d=norm_vjp(m.float()+h.float(),u.float(),head[0].float()-head[1].float())
    final=d.clone()
    errors=[]
    scale=taps[0].column('start').float().norm(dim=1)
    for tap in reversed(taps):
        d,err=tap.backward(weights,d)
        errors.append(err)
        print('backward',tap.i,round(d.norm(dim=1).median().item(),5),np.round(err,4),round(time.time()-started,1),flush=True)
    assert np.max(errors)<.25,errors
    choices=np.flatnonzero((r[idx,0]>=0)&(r[idx,2]<8))
    sample=choices[np.linspace(0,len(choices)-1,128,dtype=int)]
    check=validate(live,mid,[questions[k] for k in idx[sample]],d[sample],scale[sample],margin[sample])
    print('calibration',check,flush=True)
    angles={}
    for level,g,active,v in [(23,d,midids,midz),(47,final,ids,z)]:
        lengths=g.norm(dim=-1)
        unit=g/lengths[:,None]
        value=torch.linalg.eigvalsh(unit.T@unit).clamp_min(0)
        angles[str(level)]=dict(leading=float(value[-1]/value.sum()),
                     participation=float(value.sum()**2/value.square().sum()),median=float(lengths.median()))
        assert torch.isfinite(v).all() and lengths.min()>0
        torch.save(tuple(x.detach().contiguous().cpu().clone() for x in
                         (torch.as_tensor(idx),active,v,margin,g)),HERE/f'layer{level}.pt')
    mid.close()
    weights.close()
    done(started,training=len(idx),check=check,alignment=angles,max_error=np.max(errors).item(),
         mean_error=np.mean(errors,axis=0).tolist(),train_gt=False)
    cleanup()


if __name__=='__main__':
    main()
