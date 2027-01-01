"""Fit commands at observed old-option prefixes, using the same unassisted student contexts."""
from io328 import *
if __name__=='__main__':import devices
import math,copy
import torch
from statistics import mean
from learn import Learner,publish,MAX_KL,RATE,TEMP
from prior import PENALTY,protect
from distill import start,rows_from,divergence
from loss import loss
from measure import ARMS
from credit import schedule,STEPS

def fit(model,tag,examples,sched,anchors):
    assert tag in ARMS[1:]and len(sched)==STEPS
    then=time.monotonic();torch.cuda.reset_peak_memory_stats()
    initial=start(model,weights('G4'))
    guard=model.probe(anchors)
    opt=torch.optim.AdamW(model.params,lr=RATE,weight_decay=0.,foreach=False)
    rate=RATE;history=[];rejects=[]
    for step,batch in enumerate(sched):
        opt.zero_grad(set_to_none=True)
        assert 12<=len(batch)<=24
        losses=[];tokens=used=0
        for i,mass,n in batch:
            assert n==len(examples[i]['y']) and mass>=0
            val=loss(model,examples[i])
            if not torch.isfinite(val):raise FloatingPointError('nonfinite action loss')
            (val*mass).backward()
            losses.append(mass*float(val.detach()));tokens+=n;used+=int(mass>0)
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
                history.append(dict(step=step+1,rate=rate,norm=norm,kl=kl,tokens=tokens,visits=len(batch),used=used,loss=sum(losses)))
                accepted=True
                break
            rejects.append(dict(step=step+1,rate=rate,kl=kl))
            with torch.no_grad():
                for p,z in zip(model.params,params,strict=True):p.copy_(z)
            opt.load_state_dict(copy.deepcopy(old))
            rate*=.5
        if not accepted:break
        if step%6==5 or step==0:log('fit',tag,step+1,round(sum(losses),5),round(kl,6),rate)
    opt.zero_grad(set_to_none=True)
    final=divergence(model,anchors,guard);assert final<=MAX_KL
    info=dict(history=history,updates=len(history),rejected=rejects,old_kl=final,
              tokens=sum(v['tokens']for v in history),seconds=time.monotonic()-then,
              reserved_mib=round(torch.cuda.max_memory_reserved()/1048576))
    publish(dict(dst=weights(tag)),dict(params=model.snapshot(),optimizer=initial['optimizer']),info)
    log('done',tag,len(history),round(final,6))

def main():
    from transformers import AutoModelForCausalLM
    assert not Path('sealed').exists()and not out('validation').exists()
    assert TEMP==.85 and RATE==3.e-5 and MAX_KL==.02 and torch.cuda.device_count()==1
    chosen=read(out('chosen'));assert chosen['ready']
    notes=read(out('contexts'))
    cal=read(out('calibration'))
    assert all((notes[x['note']]['idx'],notes[x['note']]['t'],notes[x['note']]['rep'])==
               (x['idx'],x['t'],x['rep'])for x in cal['runs']if x['note']>=0)
    assert cal['lengths']==[len(j['y'])for j in notes]
    anchors=rows_from(out('anchors'));assert len(anchors)==16
    torch.cuda.set_per_process_memory_fraction(.30,0)
    net=AutoModelForCausalLM.from_pretrained('./model',local_files_only=True,torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').to('cuda:0')
    model=Learner(net)
    for tag in ARMS[1:]:
        if (Path(weights(tag))/'stats.json').exists():continue
        fit(model,tag,notes,schedule(cal,chosen,tag),anchors)

if __name__=='__main__':main()
