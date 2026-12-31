"""Simultaneous fixed-rate exposure test using the three schedules fixed before scoring."""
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
from measure import ARMS
RATE=LR/4

def fit(model,tag,data,anchors):
    t=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    src=start(model,weights('n4'))
    reference=model.probe(anchors)
    opt=torch.optim.AdamW(model.params,lr=RATE,weight_decay=0.,foreach=False)
    before=monitor(model,data['ref'])
    stats=[];rejects=[]
    for step,batch in enumerate(data['orders']):
        opt.zero_grad(set_to_none=True)
        metric=[];bad=tokens=0
        for w in batch:
            rows,invalid=form(data,w,False)
            bad+=invalid;tokens+=sum(len(a['y'])for a in rows)
            val=combine(ce(model,rows[0]),ce(model,rows[1]),False)
            if not torch.isfinite(val):raise FloatingPointError('invalid command score')
            (val/BATCH).backward()
            metric.append(float(val.detach()))
        for k in range((step%4)*4,(step%4+1)*4):
            protect(model,anchors[k],reference[k],PENALTY/4)
        norm=float(torch.nn.utils.clip_grad_norm_(model.params,1.,error_if_nonfinite=True))
        if norm==0:break
        saved=[p.detach().clone() for p in model.params]
        opt.step()
        if not all(torch.isfinite(p).all() for p in model.params):
            raise FloatingPointError('nonfinite parameters')
        kl=divergence(model,anchors,reference)
        if not math.isfinite(kl):raise FloatingPointError('nonfinite constraint')
        if kl>MAX_KL:
            rejects.append(dict(step=step+1,rate=RATE,kl=kl))
            with torch.no_grad():
                for p,a in zip(model.params,saved,strict=True):p.copy_(a)
            break
        stats.append(dict(step=step+1,rate=RATE,batch=mean(metric),norm=norm,kl=kl,
                          commands=BATCH*2,invalid=bad,tokens=tokens))
        if step%12==11 or step==0:log('fit',tag,step+1,round(mean(metric),5),round(kl,6),RATE)
        if step+1 in (24,96):
            params=model.snapshot()
            after=monitor(model,data['ref'])
            info=dict(history=stats,before=before,after=after,old_kl=kl,updates=len(stats),rate=RATE,
                  reserved_mib=round(torch.cuda.max_memory_reserved()/1048576),
                  **{k:sum(z[k] for z in stats)for k in ('commands','invalid','tokens')})
            dst=Path(weights(tag+str(step+1)))
            if dst.exists():
                assert read(dst/'stats.json')['history']==stats
            else:
                publish(dict(dst=dst),dict(params=params,optimizer=src['optimizer']),info)
    opt.zero_grad(set_to_none=True)
    final=dict(history=stats,rejected=rejects,updates=len(stats),seconds=time.monotonic()-t)
    save(out('done'+tag),final)
    log('done',tag,len(stats),rejects)

def main():
    from transformers import AutoModelForCausalLM
    from tokenizers import Tokenizer
    assert not Path('sealed').exists()and torch.cuda.device_count()==1
    assert MAX_KL==.02 and STEPS==96 and BATCH==4 and RATE==.000025
    tok=Tokenizer.from_file('model/tokenizer.json')
    data=read(out('inputs'))
    meta=pool(read('chosen.json'),read('cases.json'),data,tok)
    order=reference_schedule(data,schedule(data))
    prev=read(Path('../trial352')/out('audit'))
    variants={};audit={}
    for name in ARMS[1:]:
        variants[name],audit[name]=make(name,data,meta,order)
        assert audit[name]==prev[name]
    save(out('audit'),audit)
    anchors=rows_from(out('anchors'))
    assert len(anchors)==16
    torch.cuda.set_per_process_memory_fraction(.30,0)
    net=AutoModelForCausalLM.from_pretrained('./model',local_files_only=True,torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').to('cuda:0')
    model=Learner(net)
    actual={}
    for tag in ARMS[1:]:
        if not out('done'+tag).exists():fit(model,tag,variants[tag],anchors)
        actual[tag]=read(out('done'+tag))
    shortest=min(x['updates']for x in actual.values())
    common=96 if shortest>=96 else 24 if shortest>=24 else 0
    if common:
        for tag in actual:
            dst=Path(weights(tag));origin=Path(weights(tag+str(common)))
            assert read(origin/'stats.json')['updates']==common
            if not dst.exists():dst.symlink_to(origin.name)
            assert dst.samefile(origin)
    save(out('budget'),dict(fits=actual,common=common))
    log('matched',common)

if __name__=='__main__':main()
