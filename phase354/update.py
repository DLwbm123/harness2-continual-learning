"""Learn changes in the relative likelihood of two commands after a shared original response prefix."""
from io328 import *
if __name__=='__main__':import devices
from collections import defaultdict,Counter
from statistics import mean
from random import Random
import math,copy
import torch
from learn import Learner,publish,MAX_KL,RATE,TEMP
from prior import PENALTY,protect
from distill import start,rows_from,divergence
from measure import ARMS,schedule
from loss import scores,objective

def fit(model,tag,examples,sched,anchors):
    assert tag in ARMS[2:]and len(sched)==24
    then=time.monotonic();torch.cuda.reset_peak_memory_stats()
    initial=start(model,weights('G4'))
    reference=scores(model,examples)
    guard=model.probe(anchors)
    opt=torch.optim.AdamW(model.params,lr=RATE,weight_decay=0.,foreach=False)
    rate=RATE;history=[];rejects=[]
    for step,batch in enumerate(sched):
        opt.zero_grad(set_to_none=True)
        assert len(batch)==8
        losses=[];tokens=0
        for i in batch:
            val,n=objective(model,tag,examples[i],reference[i])
            if not torch.isfinite(val):raise FloatingPointError('nonfinite action loss')
            (val/len(batch)).backward()
            losses.append(float(val.detach()));tokens+=n
        for k in range((step%4)*4,(step%4+1)*4):protect(model,anchors[k],guard[k],PENALTY/4)
        norm=float(torch.nn.utils.clip_grad_norm_(model.params,1.,error_if_nonfinite=True))
        if norm==0:break
        old=copy.deepcopy(opt.state_dict())
        params=[p.detach().clone()for p in model.params]
        grads=[p.grad.clone()for p in model.params]
        accepted=False
        for trial in range(3):
            if rate<RATE/16:break
            opt.param_groups[0]['lr']=rate
            for p,d in zip(model.params,grads,strict=True):p.grad=d.clone()
            opt.step()
            if not all(torch.isfinite(p).all()for p in model.params):
                raise FloatingPointError('nonfinite weights')
            kl=divergence(model,anchors,guard)
            if not math.isfinite(kl):raise FloatingPointError('nonfinite divergence')
            if kl<=MAX_KL:
                history.append(dict(step=step+1,rate=rate,norm=norm,kl=kl,tokens=tokens,loss=mean(losses)))
                accepted=True
                break
            rejects.append(dict(step=step+1,rate=rate,kl=kl))
            with torch.no_grad():
                for p,z in zip(model.params,params,strict=True):p.copy_(z)
            opt.load_state_dict(copy.deepcopy(old))
            rate*=.5
        if not accepted:break
        if step%6==5 or step==0:log('fit',tag,step+1,round(mean(losses),5),round(kl,6),rate)
    opt.zero_grad(set_to_none=True)
    after=scores(model,examples)
    effect=[]
    for x,a,b in zip(examples,reference,after,strict=True):
        j=int(x['verified']<0)
        assert all(math.isfinite(v)for v in a+b)
        effect.append(dict(idx=x['idx'],rep=x['rep'],positive=b[j]-a[j],negative=b[1-j]-a[1-j]))
    final=divergence(model,anchors,guard);assert final<=MAX_KL
    info=dict(history=history,updates=len(history),rejected=rejects,old_kl=final,
              tokens=sum(v['tokens']for v in history),effects=effect,seconds=time.monotonic()-then,
              reserved_mib=round(torch.cuda.max_memory_reserved()/1048576))
    publish(dict(dst=weights(tag)),dict(params=model.snapshot(),optimizer=initial['optimizer']),info)
    log('done',tag,len(history),round(final,6))

def main():
    from transformers import AutoModelForCausalLM
    assert not Path('sealed').exists()and not out('validation').exists()
    assert TEMP==.85 and RATE==3.e-5 and MAX_KL==.02 and torch.cuda.device_count()==1
    choice=read(out('chosen'))
    assert choice['ready']
    meta=read(out('calibration'))['meta'];notes=read(out('contexts'));data=[]
    for i in choice['use']:
        x=notes[i];v=meta[i]
        assert x['idx']==v['idx']==i and all(x['notes'])
        for j,h in enumerate(x['notes']):
            data.append(dict(idx=i,rep=j,p=x['p']+h,commands=x['commands'],
                logged=v['logged'][0]-v['logged'][1],verified=choice['differences'][i]))
    sched=schedule(meta,choice)
    assert len(data)==2*len(choice['use']) and max(max(b)for b in sched)<len(data)
    anchors=rows_from(out('anchors'));assert len(anchors)==16
    torch.cuda.set_per_process_memory_fraction(.30,0)
    net=AutoModelForCausalLM.from_pretrained('./model',local_files_only=True,torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').to('cuda:0')
    model=Learner(net)
    for tag in ARMS[2:]:
        if not (Path(weights(tag))/'stats.json').exists():fit(model,tag,data,sched,anchors)

if __name__=='__main__':main()
