"""Balance ordinary decision supervision with interventions on the requested destination."""
from io328 import *
if __name__=='__main__':import devices
import copy,math,random
from statistics import mean
from collections import Counter
import torch
from learn import Learner,publish,MAX_KL
from distill import start,rows_from,divergence
from prior import LR,PENALTY,protect
from paired import schedule,form,ce,STEPS

def choose(s,j):
    return dict(p=s['p']+s['pool'][j],y=s['y'])

def schedule_mix(old,data):
    by={}
    for i,x in enumerate(data['items']):
        by.setdefault(x['q'],[]).append(i)
    rng=random.Random(34841);queue={q:[] for q in by};order=[]
    for t,edges in enumerate(schedule(old)):
        if not order:order=sorted(by);rng.shuffle(order)
        q=order.pop()
        if not queue[q]:queue[q]=list(by[q]);rng.shuffle(queue[q])
        idx=queue[q].pop()
        x=data['items'][idx]
        seq=[data['notes'][str(x[key])] for key in ('a','b')]
        positions=[rng.randrange(1,len(rows)) if t%2 and len(rows)>1 else 0 for rows in seq]
        aux=[rows[j] for rows,j in zip(seq,positions,strict=True)]
        chosen=[rng.randrange(len(z['pool'])) for z in aux]
        base=[r for pair in edges[:3] for r in form(old,pair,False)[0]]
        batch=base+[choose(z,k) for z,k in zip(aux,chosen,strict=True)]
        assert len(batch)==8 and all(len(r['p'])+len(r['y'])<=20480 for r in batch)
        reg=None
        if not t%2:
            reg=(aux,[z['pool'][k] for z,k in zip(aux,chosen,strict=True)],x['at'])
        yield idx,batch,reg

def sensitivity(model,rows,reason,i):
    common=rows[0]['y'][:i]
    a,b=[x['y'][i] for x in rows]
    assert common==rows[1]['y'][:i] and a!=b
    vals=[]
    for v in rows:
        p=v['p']+reason+common
        assert 0<len(p)<20480
        # Predict at the fork, using identical generated text and common command prefix.
        z=model.logp(model.hidden(dict(p=p,y=[a]),'p'))[0]
        vals.append(z[a]-z[b])
    return (vals[0]-vals[1])/2

def contrast(model,info,rate):
    rows,reasons,loc=info
    scores=[]
    with torch.set_grad_enabled(rate>0):
        for r in reasons:
            h=sensitivity(model,rows,r,loc)
            gap=torch.nn.functional.softplus(math.log(4.)-h)
            if not torch.isfinite(gap):raise FloatingPointError('nonfinite sensitivity')
            if rate:(gap*(rate/len(reasons))).backward()
            scores.append(float(h.detach()))
    return mean(scores)

@torch.no_grad()
def diagnostic(model,data):
    gaps=[];losses=[]
    for edge in data['items']:
        v=[data['notes'][str(edge[tag])][0] for tag in ('a','b')]
        gaps.append(contrast(model,(v,[x['pool'][0] for x in v],edge['at']),0.))
        losses.extend(float(ce(model,choose(x,0))) for x in v)
    return dict(gap=mean(gaps),positive=sum(h>0 for h in gaps),n=len(gaps),loss=mean(losses))

def fit(model,tag,old,data,anchors):
    stamp=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    init=start(model,weights('n4'))
    ref=model.probe(anchors)
    opt=torch.optim.AdamW(model.params,lr=LR,weight_decay=0.,foreach=False)
    before=diagnostic(model,data)
    exposure=Counter()
    trail=[];rejections=[]
    rate=LR
    for step,(idx,batch,reg) in enumerate(schedule_mix(old,data)):
        opt.zero_grad(set_to_none=True)
        vals=[]
        for x in batch:
            term=ce(model,x)
            if not torch.isfinite(term):raise FloatingPointError('invalid command loss')
            (term/8.).backward()
            vals.append(float(term.detach()))
        margin=contrast(model,reg,1./8.) if reg and tag=='G' else None
        for j in range((step%4)*4,(step%4+1)*4):
            protect(model,anchors[j],ref[j],PENALTY/4)
        norm=float(torch.nn.utils.clip_grad_norm_(model.params,1.,error_if_nonfinite=True))
        if norm==0:break
        oldparams=[p.detach().clone() for p in model.params]
        state=copy.deepcopy(opt.state_dict())
        gradients=[p.grad.detach().clone() for p in model.params]
        kept=False
        for _ in range(3):
            if rate<LR/16:break
            opt.param_groups[0]['lr']=rate
            for p,g in zip(model.params,gradients,strict=True):p.grad=g.clone()
            opt.step()
            if not all(torch.isfinite(p).all() for p in model.params):raise FloatingPointError('invalid update')
            kl=divergence(model,anchors,ref)
            if kl<=MAX_KL:
                trail.append(dict(step=step+1,batch=mean(vals),kl=kl,rate=rate,margin=margin,
                                  norm=norm,tokens=sum(len(r['y']) for r in batch)))
                exposure.update([idx])
                kept=True
                break
            rejections.append(dict(step=step+1,kl=kl,rate=rate))
            with torch.no_grad():
                for p,b in zip(model.params,oldparams,strict=True):p.copy_(b)
            opt.load_state_dict(copy.deepcopy(state))
            rate*=.5
        if not kept:break
        if not step or step%12==11:log('fit',tag,step+1,round(mean(vals),5),round(kl,6))
    opt.zero_grad(set_to_none=True)
    final=divergence(model,anchors,ref)
    assert final<=MAX_KL
    after=diagnostic(model,data)
    params=model.snapshot()
    changes=sum(not torch.equal(t.bfloat16(),init['params'][k].bfloat16()) for k,t in params.items())
    v=dict(before=before,after=after,updates=len(trail),old_kl=final,changes=changes,
           seen=len(exposure),commands=len(trail)*8,additional_passes=4*sum(s['margin'] is not None for s in trail),
           history=trail,rejected=rejections,seconds=time.monotonic()-stamp,
           reserved_mib=round(torch.cuda.max_memory_reserved()/1048576))
    publish(dict(dst=weights(tag)),dict(params=params,optimizer=init['optimizer']),v)
    log('fit done',tag,len(trail),final,after)

def main():
    from transformers import AutoModelForCausalLM
    assert torch.cuda.device_count()==1 and not Path('sealed').exists()
    assert read(out('selection'))['ready'] and STEPS==96
    torch.cuda.set_per_process_memory_fraction(.30,0)
    net=AutoModelForCausalLM.from_pretrained('./model',local_files_only=True,torch_dtype=torch.bfloat16,
          attn_implementation='sdpa').to('cuda:0')
    model=Learner(net)
    old=read(out('inputs'))
    data=read(out('targets'))
    anchors=rows_from(out('anchors'))
    assert len(anchors)==16 and len(old['edges'])==43
    for tag in ('J','G'):
        if not (Path(weights(tag))/'stats.json').is_file():fit(model,tag,old,data,anchors)

if __name__=='__main__':main()
