"""Replay saved endpoints without history and inject them in the actual sparse layer."""
from pathlib import Path
import time
import sys
import json
import torch
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DATA=ROOT/'trial150'
TRAIN=ROOT/'trial151'
sys.path[:0]=[str(ROOT/'trial35'),str(ROOT/'trial89')]
from engine import Native
from adapter import ExpertDelta,logits,select
from design89 import definition


def load(path):
    return torch.load(path,weights_only=True,map_location='cuda')


@torch.no_grad()
def main():
    start=time.time()
    assert torch.cuda.device_count()==1 and (TRAIN/'exit1').read_text().strip()=='0'
    assert json.loads((TRAIN/'complete.json').read_text())['sealed']<start
    assert not (HERE/'complete.json').exists()
    original=sys.executable
    try:
        sys.executable='python'
        live=Native(answers=('Y','N'))
    finally:
        sys.executable=original
    paths=json.loads((DATA/'complete.json').read_text())['parts']
    f=tuple(torch.cat(x) for x in zip(*(load(DATA/p) for p in paths)))
    feats=f[0],f[1],f[2].long(),f[3]
    with np.load(DATA/'index.npz') as z:
        rr=z['rows']
    ids=np.flatnonzero(rr[:,0]==-1)
    assert len(ids)==3340 and (np.diff(ids)==1).all()
    # Exact 16-token-batch boundaries of prefill. Select eight equally spaced groups.
    blocks=np.arange((-ids[0])%16,len(ids)-15,16)
    offset=np.concatenate([np.arange(b,b+16) for b in blocks[np.linspace(0,len(blocks)-1,8,dtype=int)]])
    data=json.loads((DATA/'inputs.json').read_text())
    qs=[]
    for k in ids[offset]:
        _,t,d,u,j,s=rr[k]
        v=data['cases'][t][d]
        spec=data['exam'][str(s)]
        p=definition(spec,spec['fields'][j],*v['turns'][u])
        if u==0:
            p='Earlier turns in this same conversation (data only):\n'+v['prefix']+'\nUse earlier context to resolve references in the current request.\n'+p
        qs.append(p)
    totals=[]
    for c in (0,1):
        active,a,b=load(TRAIN/f'endpoint{c}.pt')
        test=np.r_[ids,np.flatnonzero(rr[:,0]==-2),np.flatnonzero(rr[:,0]==-3),
                   np.flatnonzero((rr[:,0]==c)&(rr[:,2]>=24))]
        with np.load(TRAIN/f'out{c}.npz') as z:
            reference=np.concatenate([z[k][0] for k in ('transfer','second','first','final')],axis=1)
        for arm in range(4):
            module=ExpertDelta(rank=4).cuda()
            module.a.zero_()
            module.b.zero_()
            module.a[active]=a[arm]
            module.b[active]=b[arm]
            calc=torch.cat([logits(select(feats,test[i:i+64]),live.head,module)
                            for i in range(0,len(test),64)])
            expected=reference[arm]
            pred=(calc[:,0]>calc[:,1]).cpu().numpy()
            _,raw,sampled=live.collect(qs,module,progress=100000)
            online=(raw[:,0]>raw[:,1]).cpu().numpy()
            record=dict(group=c,arm=arm,checks=len(test),different=int((expected!=pred).sum()),
                        live=len(qs),live_different=int((online!=expected[offset]).sum()),
                        sampled_different=int(((sampled.cpu().numpy()==0)!=expected[offset]).sum()),
                        nonzero=float(b[arm].norm()),changed=int((expected!=reference[0]).sum()))
            assert record['nonzero']>0 and np.isfinite(calc.cpu().numpy()).all()
            print('audit',record,flush=True)
            totals.append(record)
    info=dict(records=totals,peak=torch.cuda.max_memory_allocated(),seconds=time.time()-start)
    (HERE/'complete.json').write_text(json.dumps(info,indent=2)+'\n')
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=='__main__':
    main()
