"""No-label numerical audit of the isolated cache differences, without changing any score."""
import json,time
import torch
import numpy as np
from capture import questions,ROOT,HERE,load,new_model,cleanup,done
from shared import m
from adapter import ExpertDelta,select
import firstpack
from exact import logits
from engine import BATCH


@torch.no_grad()
def main():
    start=time.time()
    assert BATCH==16 and torch.cuda.device_count()==1
    model=new_model()
    audit=[]
    for trial in (225,227,229,231,233,235,239,241,243):
        folder=ROOT/f'trial{trial}'
        assert (folder/'exit1').read_text().strip()=='0'
        record=load_result(folder)
        n=record['source']
        items=[z for z in record['results'] if z['different']>0]
        if not items:
            continue
        training=ROOT/f'trial{n}'
        doc=load_result(training)
        data=ROOT/('trial'+str(doc['inputs']))
        if doc['inputs']==237:
            obj=load(data)
            rows,prompts=firstpack.pack(-5,obj['cases'],obj['exam'])
        else:
            rows,prompts=questions(data)
        with np.load(data/'primary.npz') as f:
            assert np.array_equal(rows,f['rows'])
        feats=m.load(data/'primary.pt')
        for q in items:
            c,t,j,k,w=[q[v] for v in ('c','condition','j','k','stage')]
            active,a,b=m.load(training/f'{w}{t}_{c}_{j}.pt')[:3]
            idx=doc['slots'].index(k)
            module=ExpertDelta(rank=a.shape[2]).cuda()
            module.a.zero_()
            module.b.zero_()
            module.a[active]=a[idx]
            module.b[active]=b[idx]
            with np.load(training/f'out{c}.npz') as f:
                expected=f['transfer'][t,j,k,0] if w=='w' else f['pretransfer'][t,j,0,k,0]
            out=torch.cat([logits(select(feats,np.arange(h,min(h+128,len(rows)))),model.head,module)
                           for h in range(0,len(rows),128)])
            offline=(out[:,0]>out[:,1]).cpu().numpy()
            bad=np.flatnonzero(expected!=offline)
            assert len(bad)==q['different']
            for p in bad:
                h=int(p)//BATCH*BATCH
                _,actual,_=model.collect(prompts[h:h+BATCH],module,progress=100000)
                margin=float(actual[p-h,0]-actual[p-h,1])
                cached=float(out[p,0]-out[p,1])
                assert np.isfinite([margin,cached]).all()
                audit.append(dict(source=n,group=c,objective=t,stage=w,arm=doc['arms'][k],
                            matches_saved=bool((margin>0)==expected[p]),
                            matches_cached=bool((margin>0)==offline[p]),
                            native_abs=abs(margin),cache_abs=abs(cached),same_scores=bool(margin==cached)))
                print('checked',n,int(k),len(audit),round(time.time()-start,1),flush=True)
    assert len(audit)>=2
    done(start,train_gt=False,inspection=audit)
    cleanup()


def load_result(folder):
    return json.loads((folder/'complete.json').read_text())


if __name__=='__main__':
    main()
