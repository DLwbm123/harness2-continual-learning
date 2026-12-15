"""Only materialize unlabelled model inputs. No task outcomes enter this stage."""
from pathlib import Path
import sys
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'trial153'))
from shared import HERE,ROOT,done
from native import new_model,cleanup
from inputs import load,pack,definition
from adapter import logits
from pairs import training_pairs


def questions(folder):
    data=load(folder)
    assert set(data)=={'cases','exam'}
    assert len(data['cases'])>=10 and len({len(b) for b in data['cases']})==1
    return pack(-5,data['cases'],data['exam'])


def encode(live,rr,qs,tag,shift=0,*,strict=False):
    assert len(rr)==len(qs) and len(qs)>0
    order=np.roll(np.arange(len(qs)),shift)
    inv=np.argsort(order)
    blocks=[]
    values=[]
    bad=legacy=0
    if strict:
        import exact
        assert abs(live.norm.variance_epsilon-1.e-6)<1.e-12
    for a in range(0,len(rr),512):
        batch=[qs[i] for i in order[a:a+512]]
        f,z,_=live.collect(batch,progress=100000)
        check=logits(f,live.head)
        if strict:
            legacy+=int(((z[:,0]>z[:,1])!=(check[:,0]>check[:,1])).sum())
            check=exact.logits(f,live.head)
            assert torch.isfinite(check).all()
        bad+=int(((z[:,0]>z[:,1])!=(check[:,0]>check[:,1])).sum())
        assert torch.isfinite(z).all() and torch.isfinite(f[-1]).all()
        blocks.append(f)
        values.append(z[:,0]-z[:,1])
        print('positions',tag,a+len(batch),flush=True)
    print("disagreements",tag,bad,legacy,flush=True)
    assert bad<.001*len(rr),(bad,legacy,len(rr))
    torch.save(tuple(torch.cat(v)[inv].cpu().contiguous().clone() for v in zip(*blocks)),HERE/(tag+'.pt'))
    np.savez_compressed(HERE/(tag+'.npz'),rows=rr,margin=torch.cat(values)[inv].cpu().numpy())
    return [len(rr),bad]+([legacy] if strict else [])


def main(strict=False):
    start=time.time()
    assert torch.cuda.device_count()==1 and not (HERE/'complete.json').exists()
    assert not any((HERE/k).exists() for k in ('labels.json','events.npz','local_ids.json','train.npz'))
    rr,texts=questions(HERE)
    q,s=training_pairs(load(ROOT/'trial131'),definition)
    assert not set(np.array(q)[:,1]).intersection(rr[:,5]) and not set(texts).intersection(s)
    live=new_model()
    info={}
    if HERE.name=='trial169':
        info['contrast']=encode(live,np.asarray(q,dtype=np.int32),s,'contrast')
    info['primary']=encode(live,rr,texts,'primary',strict=strict)
    if HERE.name!='trial169':
        info['secondary']=encode(live,rr,texts,'secondary',8,strict=strict)
    done(start,train_gt=False,inputs=info)
    cleanup()


if __name__=='__main__':
    main()
