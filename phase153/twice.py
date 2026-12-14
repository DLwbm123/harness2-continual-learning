"""Two frozen prefill layouts, no references. Only the first is primary."""
from pathlib import Path
import sys
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'trial153'))
from shared import HERE,ROOT,done
from native import new_model,cleanup
from inputs import load,pack
from adapter import logits


def holdout(folder):
    data=load(folder)
    assert set(data)=={'cases','exam'} and len(data['cases'])==20
    assert all(len(b)==32 for b in data['cases'])
    rr,q=pack(-5,data['cases'],data['exam'])
    assert len(rr)==len(q)==3111
    return rr,q


def main():
    start=time.time()
    assert torch.cuda.device_count()==1 and (ROOT/'trial165'/'exit1').read_text().strip()=='0'
    assert not any((HERE/k).exists() for k in ('labels.json','events.npz','local_ids.json','train.npz'))
    live=new_model()
    rows,texts=holdout(HERE)
    scores=[]
    mismatches=[]
    for shift in (0,8):
        blocks=[]
        values=[]
        order=np.roll(np.arange(len(rows)),shift)
        inv=np.argsort(order)
        bad=0
        for a in range(0,len(rows),512):
            q=[texts[i] for i in order[a:a+512]]
            f,z,_=live.collect(q,progress=100000)
            check=logits(f,live.head)
            bad+=int(((check[:,0]>check[:,1])!=(z[:,0]>z[:,1])).sum())
            assert torch.isfinite(z).all() and torch.isfinite(f[-1]).all()
            values.append(z[:,0]-z[:,1])
            blocks.append(f)
            print('block',shift,a+len(q),round(time.time()-start,1),flush=True)
        assert bad<.001*len(rows)
        mismatches.append(bad)
        scores.append(torch.cat(values)[inv].cpu().numpy())
        torch.save(tuple(torch.cat(v)[inv].cpu().contiguous().clone() for v in zip(*blocks)),HERE/f'f{shift}.pt')
    np.savez_compressed(HERE/'base.npz',rows=rows,margin=np.stack(scores))
    done(start,positions=len(rows),mismatch=mismatches,train_gt=False)
    cleanup()


if __name__=='__main__':
    main()
