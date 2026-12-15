"""Development only, no formal scores. Run before freezing the evaluation."""
from pathlib import Path
import time, json
import torch
import fit

work=Path(__file__).parent.resolve()
cfg=json.loads((work/'setup.json').read_text())
src=work.parent/f"trial{cfg['source']}"/'table'
assert not list(src.glob('test*.pt'))
head=fit.Head(src/'head.pt')
dev=[fit.Data(src/f'dev{i}.pt',True) for i in range(10)]
start=time.time()
acc={k:[]for k in fit.ARMS}
nll={k:[]for k in fit.ARMS}
@torch.no_grad()
def save(t,states):
    for k,ab in states.items():
        a=[];l=[]
        for i,d in enumerate(dev):
            v=d.read(head,ab)
            assert torch.isfinite(v).all()
            p=v.argmax(-1)
            a.append(int((p==d.y.view(d.n,d.j)).all(-1).sum())*100/d.n)
            l.append(float(torch.nn.functional.cross_entropy(v.reshape(-1,d.k),d.y)))
        acc[k].append(a)
        nll[k].append(l)
    (work/'progress.json').write_text(json.dumps(dict(acc=acc,nll=nll)))
    print('dev',t,[(k,round(sum(a[-1])/10,2))for k,a in acc.items()],flush=True)
states,logs=fit.run(src,cfg['seed'],save)
for k,t in acc.items():
    instant=sum(t[i+1][i]for i in range(9))/9
    print(k,'ap',round(sum(t[-1])/10,2),'forgetting',round(instant-sum(t[-1][:9])/9,2),'instant',round(instant,2))
(work/'complete.json').write_text(json.dumps(dict(acc=acc,nll=nll,timing=time.time()-start,logs=logs)))
