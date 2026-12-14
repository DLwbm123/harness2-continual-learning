"""Blind evaluation features for the additional timing-support experiment."""
import sys
from pathlib import Path
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'trial153'))
from shared import HERE,ROOT,done
from native import new_model,cleanup
from inputs import load,pack
from adapter import logits


def additional(folder):
    data=load(folder)
    assert set(data)=={'cases','exam'} and len(data['cases'])==21
    assert all(len(b)==32 for b in data['cases'])
    rr,q=pack(-5,data['cases'],data['exam'])
    assert len(rr)==len(q)==3643
    return rr,q


def main():
    start=time.time()
    assert torch.cuda.device_count()==1 and not (HERE/'complete.json').exists()
    assert not any((HERE/k).exists() for k in ('labels.json','events.npz','local_ids.json','train.npz'))
    live=new_model()
    rows,texts=additional(HERE)
    blocks=[]
    scores=[]
    bad=0
    for a in range(0,len(rows),512):
        batch=texts[a:a+512]
        f,z,_=live.collect(batch,progress=100000)
        check=logits(f,live.head)
        bad+=int(((check[:,0]>check[:,1])!=(z[:,0]>z[:,1])).sum())
        assert torch.isfinite(z).all() and torch.isfinite(f[-1]).all()
        scores.append(z[:,0]-z[:,1])
        blocks.append(f)
        print('block',a+len(batch),round(time.time()-start,1),flush=True)
    assert bad<.001*len(rows)
    np.savez_compressed(HERE/'base.npz',rows=rows,margin=torch.cat(scores).cpu().numpy())
    torch.save(tuple(torch.cat(v).cpu().contiguous().clone() for v in zip(*blocks)),HERE/'features.pt')
    done(start,positions=len(rows),mismatch=bad,train_gt=False)
    cleanup()


if __name__=='__main__':
    main()
