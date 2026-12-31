"""Apply the existing 96-step update to previously frozen command schedules."""
from io328 import *
if __name__=='__main__':import devices
import torch,copy,random,math
from collections import Counter
from statistics import mean
from learn import Learner,publish,MAX_KL
from distill import start,rows_from,divergence
from prior import PENALTY,LR,protect
from paired import schedule,monitor,form,combine,ce,STEPS,BATCH
from balance import make,reference_schedule,pool,SEEDS
def fit(model,tag,data,anchors):
    t=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    src=start(model,weights('n4'))
    reference=model.probe(anchors)
    opt=torch.optim.AdamW(model.params,lr=LR,weight_decay=0.,foreach=False)
    before=monitor(model,data['ref'])
    rate=LR
    stats=[];rejects=[];exposure=Counter()
    for step,batch in enumerate(data['orders']):
        opt.zero_grad(set_to_none=True)
        metric=[];bad=share=tokens=0
        for w in batch:
            flag=False
            rows,invalid=form(data,w,flag)
            bad+=invalid;share+=int(flag);tokens+=sum(len(a['y']) for a in rows)
            val=combine(ce(model,rows[0]),ce(model,rows[1]),False)
            if not torch.isfinite(val):raise FloatingPointError('invalid command score')
            (val/BATCH).backward()
            metric.append(float(val.detach()))
        for k in range((step%4)*4,(step%4+1)*4):
            protect(model,anchors[k],reference[k],PENALTY/4)
        norm=float(torch.nn.utils.clip_grad_norm_(model.params,1.,error_if_nonfinite=True))
        if norm==0:break
        saved=[p.detach().clone() for p in model.params]
        old=copy.deepcopy(opt.state_dict())
        g=[p.grad.clone() for p in model.params]
        kept=False
        for trial in range(3):
            if rate<LR/16:break
            opt.param_groups[0]['lr']=rate
            for p,d in zip(model.params,g,strict=True):p.grad=d.clone()
            opt.step()
            if not all(torch.isfinite(p).all() for p in model.params):raise FloatingPointError('invalid weights')
            kl=divergence(model,anchors,reference)
            if kl<=MAX_KL:
                stats.append(dict(step=step+1,rate=rate,batch=mean(metric),norm=norm,kl=kl,
                                  commands=BATCH*2,invalid=bad,reused=share,tokens=tokens))
                exposure.update(u[0] for u in batch)
                kept=True
                break
            rejects.append(dict(step=step+1,rate=rate,kl=kl))
            with torch.no_grad():
                for p,a in zip(model.params,saved,strict=True):p.copy_(a)
            opt.load_state_dict(copy.deepcopy(old))
            rate*=.5
        if not kept:break
        if step%12==11 or step==0:log('fit',tag,step+1,round(mean(metric),5),round(kl,6),rate)
    opt.zero_grad(set_to_none=True)
    end=divergence(model,anchors,reference)
    assert end<=MAX_KL
    after=monitor(model,data['ref'])
    params=model.snapshot()
    changes=sum(not torch.equal(a.bfloat16(),src['params'][k].bfloat16())for k,a in params.items())
    info=dict(history=stats,rejected=rejects,before=before,after=after,old_kl=end,edges=len(exposure),
              updates=len(stats),changes=changes,seconds=time.monotonic()-t,
              reserved_mib=round(torch.cuda.max_memory_reserved()/1048576),
              **{k:sum(z[k] for z in stats) for k in ('commands','invalid','reused','tokens')})
    publish(dict(dst=weights(tag)),dict(params=params,optimizer=src['optimizer']),info)
    log('done',tag,len(stats),len(exposure),end)


def main():
    from transformers import AutoModelForCausalLM
    from tokenizers import Tokenizer
    assert not Path('sealed').exists()and torch.cuda.device_count()==1
    assert MAX_KL==.02 and STEPS==96 and BATCH==4
    tok=Tokenizer.from_file('model/tokenizer.json')
    data=read(out('inputs'))
    meta=pool(read('chosen.json'),read('cases.json'),data,tok)
    order=reference_schedule(data,schedule(data))
    variants={};audit={}
    for name in ('Y',*SEEDS):
        variants[name],audit[name]=make(name,data,meta,order)
    original=read(Path(weights('Y'))/'stats.json')
    assert original['tokens']==audit['Y']['tokens']==5453 and original['updates']==96
    for source,synthetic in zip(schedule(data),variants['Y']['orders'],strict=True):
        for a,b in zip(source,synthetic,strict=True):
            assert form(data,a,False)==form(variants['Y'],b,False)
    source=[x[0]for x in audit['Y']['schedule']]
    assert all([z[0]for z in a['schedule']]==source for a in audit.values())
    assert audit['T']['movement']==audit['Y']['movement']==384
    if out('audit').exists():assert read(out('audit'))==audit
    else:save(out('audit'),audit)
    anchors=rows_from(out('anchors'))
    assert len(anchors)==16
    torch.cuda.set_per_process_memory_fraction(.30,0)
    net=AutoModelForCausalLM.from_pretrained('./model',local_files_only=True,torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').to('cuda:0')
    model=Learner(net)
    for tag in SEEDS:
        if not (Path(weights(tag))/'stats.json').exists():
            fit(model,tag,variants[tag],anchors)
        s=read(Path(weights(tag))/'stats.json')
        assert s['tokens']==sum(z[-1]for z in audit[tag]['schedule'][:s['commands']])

if __name__=='__main__':main()

