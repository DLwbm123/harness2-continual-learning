"""Recompute the frozen P2 training paths and evaluate only newly set aside dialogues."""
import sys
import time
import numpy as np
import torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'trial153'))
from shared import HERE,ROOT,m,done,write_group,fit_trace,setup
from native import new_model,cleanup
from inputs import fresh
from matched import STD,SMALL,run


def main():
    start=time.time()
    assert torch.cuda.device_count()==1 and (ROOT/'trial158'/'exit1').read_text().strip()=='0'
    assert not any((HERE/k).exists() for k in ('events.npz','train.npz','labels.json','local_ids.json'))
    live=new_model()
    rr,questions=fresh(HERE)
    features=[]
    logits=[]
    for a in range(0,len(questions),512):
        f,z,_=live.collect(questions[a:a+512],progress=100000)
        features.append(f)
        logits.append(z)
        print('block',a+len(z),round(time.time()-start,1),flush=True)
    feats=[torch.cat(v) for v in zip(*features)]
    z=torch.cat(logits)
    cache,_,groups=setup()
    for weight,base in zip(live.head,(cache.norm,cache.head)):
        assert torch.equal(weight,base)
    idx=np.arange(len(rr))+len(cache.rr)
    cache.rr=np.vstack([cache.rr,rr])
    for attr,v in zip(('main','skip','ids','z'),feats):
        setattr(cache,attr,torch.cat([getattr(cache,attr),v]))
    cache.choose(groups[0][0][0][0])
    before=cache.predict(m.initial(),idx)[0]
    original=(z[:,0]>z[:,1]).cpu().numpy()
    mismatch=int((before!=original).sum())
    assert mismatch<.001*len(idx)
    np.savez_compressed(HERE/'base.npz',rows=rr,pred=original,margin=(z[:,0]-z[:,1]).cpu().numpy(),
                        ids=feats[2].short().cpu().numpy())
    # Keep only the small frozen evaluation block for repeatable projections.
    torch.save(tuple(x.cpu().contiguous().clone() for x in feats),HERE/'features.pt')
    normal=cache.train
    for c,plans in enumerate(groups):
        out=[]
        with np.load(ROOT/'trial156'/f'out{c}.npz') as previous:
            for arms,prefix in [(STD,'orig_'),(SMALL,'small_')]:
                cache.train=normal if arms==STD else lambda x,y:fit_trace(cache,x,y,.0005)[0][-1]
                records=[]
                past={k:previous[prefix+k] for k in ('take','post','final','counts')}
                for j in range(64):
                    r=run(cache,plans,c,j,arms,idx)
                    for k,x in past.items():
                        assert np.array_equal(r[k],x[j]),(k,j,arms)
                    records.append(r['transfer'])
                    if j%16==15:
                        print('replay',c,len(arms),j+1,round(time.time()-start,1),flush=True)
                out.append(np.stack(records))
        write_group(c,order=cache.order,transfer=np.concatenate(out,1))
    done(start,arms=STD+SMALL,train_gt=False,streams=128,positions=len(idx),mismatch=mismatch)
    cleanup()


if __name__=='__main__':
    main()
