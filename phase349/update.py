"""Learn the same new commands, changing only the protection on prior transitions."""
from io328 import *
if __name__=='__main__':import devices
import torch
import copy,math
from statistics import mean
from collections import Counter
from learn import Learner,publish,MAX_KL
from distill import start,rows_from,divergence
from prior import PENALTY,LR,protect
from paired import schedule,form,ce,STEPS
from mixed import schedule_mix,contrast
from archive import batches
import boundary

def source_rows(src,x,data=None):
    if src=='I':
        for edges in schedule(x):
            yield [row for edge in edges for row in form(x,edge,False)[0]],None
    else:
        assert src in ('J','G') and data
        for _,batch,reg in schedule_mix(x,data):yield batch,(reg if src=='G' else None)

def fit(model,tag,src,x,data,anchors,bank,reference):
    stamp=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    init=start(model,weights('n4'))
    anchor_ref=model.probe(anchors)
    opt=torch.optim.AdamW(model.params,lr=LR,weight_decay=0.,foreach=False)
    trail=[];rejects=[];use=Counter()
    rate=LR
    for step,((train,reg),old) in enumerate(zip(source_rows(src,x,data),batches(bank,STEPS),strict=True)):
        assert len(train)==8 and len(old)==2
        opt.zero_grad(set_to_none=True)
        risk=boundary.backward(model,tag,old,bank,reference)
        shift=math.sqrt(sum(float(p.grad.square().sum()) for p in model.params if p.grad is not None))
        values=[]
        for r in train:
            term=ce(model,r)
            if not torch.isfinite(term):raise FloatingPointError('nonfinite action loss')
            (term/8.).backward()
            values.append(float(term.detach()))
        margin=contrast(model,reg,1./8.) if reg else None
        for j in range((step%4)*4,(step%4+1)*4):
            protect(model,anchors[j],anchor_ref[j],PENALTY/4)
        norm=float(torch.nn.utils.clip_grad_norm_(model.params,1.,error_if_nonfinite=True))
        if norm==0:break
        initial=[p.detach().clone() for p in model.params]
        state=copy.deepcopy(opt.state_dict())
        gradients=[p.grad.detach().clone() for p in model.params]
        ok=False
        for _ in range(3):
            if rate<LR/16:break
            for p,g in zip(model.params,gradients,strict=True):p.grad=g.clone()
            opt.param_groups[0]['lr']=rate
            opt.step()
            if not all(torch.isfinite(p).all()for p in model.params):raise FloatingPointError('nonfinite state')
            kl=divergence(model,anchors,anchor_ref)
            if kl<=MAX_KL:
                trail.append(dict(step=step+1,batch=mean(values),kl=kl,norm=norm,margin=margin,
                                  rate=rate,risk=risk,shift=shift,tokens=sum(len(r['y']) for r in train)))
                use.update(old)
                ok=True
                break
            rejects.append(dict(step=step+1,rate=rate,kl=kl))
            with torch.no_grad():
                for p,v in zip(model.params,initial,strict=True):p.copy_(v)
            opt.load_state_dict(copy.deepcopy(state))
            rate*=.5
        if not ok:break
        if step==0 or step%12==11:log('fit',tag,step+1,round(mean(values),5),round(kl,6),round(risk,5))
    opt.zero_grad(set_to_none=True)
    end=divergence(model,anchors,anchor_ref)
    assert end<=MAX_KL
    params=model.snapshot()
    changes=sum(not torch.equal(v.bfloat16(),init['params'][k].bfloat16())for k,v in params.items())
    stats=dict(src=src,history=trail,rejected=rejects,updates=len(trail),old_kl=end,changes=changes,
            commands=8*len(trail),extra=4*len(trail),seen=len(use),seconds=time.monotonic()-stamp,
            reserved_mib=round(torch.cuda.max_memory_reserved()/1048576))
    publish(dict(dst=weights(tag)),dict(params=params,optimizer=init['optimizer']),stats)
    log('fit done',tag,len(trail),end,changes)

def main():
    from transformers import AutoModelForCausalLM
    assert torch.cuda.device_count()==1 and STEPS==96
    src=read('source.json')['src']
    torch.cuda.set_per_process_memory_fraction(.30,0)
    net=AutoModelForCausalLM.from_pretrained('./model',local_files_only=True,torch_dtype=torch.bfloat16,
          attn_implementation='sdpa').to('cuda:0')
    model=Learner(net)
    x=read(out('inputs'))
    data=read(out('targets')) if src in ('G','J') else None
    anchors=rows_from(out('anchors'))
    bank=read(out('bank'))
    assert len(anchors)==16 and len(x['edges'])==43
    start(model,weights('n4'))
    ref=boundary.references(model,bank)
    for tag in ('U','B'):
        if not (Path(weights(tag))/'stats.json').is_file():
            assert not Path('sealed').exists()
            fit(model,tag,src,x,data,anchors,bank,ref)
    assert all((Path(weights(tag))/'stats.json').is_file() for tag in ('n4','Y','U','B'))
    if not Path('sealed').is_file():save('sealed',dict(at=time.time(),models=['n4','Y','U','B']))
    diagnostics={}
    for tag in ('n4','Y','U','B'):
        start(model,weights(tag))
        diagnostics[tag]=boundary.summary(ref,model,bank)
    save(out('drift'),diagnostics)
    log('post-seal diagnostics complete')
if __name__=='__main__':main()
