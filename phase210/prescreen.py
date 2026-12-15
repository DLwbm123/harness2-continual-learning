"""Training-only check on the repeatability of the prompt schedule and delayed source behaviour."""
import time
import numpy as np
import torch
from torch.nn import functional as F
from runner import m,tr,Censored,setup,write_group,done,est
from stream import ordinary
from activation import opportunities,teach,load
from probe import pair

KEYS=['P','U','J','Q','R','M','N','A','E','I']


@torch.no_grad()
def measure(cache,states,axis,exam,source):
    ids,obj=source
    pack=m.cat([tr.project(tr.row(x,axis),axis) for x in states])
    z=est.score(cache,pack,exam)
    sign=torch.as_tensor(2*cache.rr[exam,5]-1,device=z.device)
    val=(z*sign)
    agree=(val>0).reshape(len(z),-1,2).all(-1)
    likelihood=F.logsigmoid(val).mean(1)
    p=pair(z)
    weak=obj.evaluate(est.score(cache,pack,ids))
    return torch.stack([agree.double().mean(1),likelihood,p.mean(1),weak[:,0],weak[:,1]],1).cpu().numpy()


def main():
    begin=time.time()
    cache,groups,plans=setup()
    bank=load(cache)
    axis=tr.discriminant(cache)
    for c,group in enumerate(groups):
        targets=[Censored(v[0]) for v in group]
        check=[Censored(v[2]) for v in group]
        records=[]
        for cond in (0,1):
            streams=[]
            for j,order in enumerate(cache.order):
                def current(u):
                    return plans[c][order[u]][0]
                def step(model,u,lesson=None):
                    return ordinary(cache,model,current(u),targets[order[u]],cond==0,lesson)
                cache.choose(current(0)[0])
                source=cache.rr[current(0)[0][0],5]
                hold=bank[1][source][1]
                natural=(plans[c][order[0]][1][0],check[order[0]])
                p=m.initial()
                prefix=[]
                for u in range(4):
                    p=step(p,u)
                    prefix.append(p)
                items,info=opportunities(cache,bank,c,j,current,axis,prefix)
                base=step(step(p,4),5)
                outcomes,diags=teach(p,step,current,base,axis,items)
                models=[base]+[outcomes[k][-1] for k in KEYS[1:]]
                info['checks']=np.stack([diags[k] for k in KEYS[1:]])
                info['cost']=np.array([len(x[0])-len(current(4)[0]) if x else 0 for x in [items[k] for k in KEYS[1:]]])
                stages=[]
                for u in (5,6,7):
                    if u>5:
                        cache.choose(current(0)[0])
                        updated={}
                        for x in models:
                            if id(x) not in updated:
                                updated[id(x)]=step(x,u)
                        models=[updated[id(x)] for x in models]
                    stages.append(measure(cache,models,axis,hold,natural))
                info['watch']=np.stack(stages)
                streams.append(info)
                if j%32==31 or j==0:
                    print('progress',c,cond,j+1,round(time.time()-begin,1),flush=True)
            records.append({k:np.stack([v[k] for v in streams]) for k in streams[0]})
        write_group(c,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    done(begin,train_gt=False,probes=KEYS,inputs='training only')


if __name__=='__main__':
    main()
