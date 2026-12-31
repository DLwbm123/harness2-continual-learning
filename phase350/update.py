"""Intervene on evidence from a completed new stage, optionally constraining its local loss."""
from io328 import *
if __name__=='__main__': import devices
import copy,math,random
from statistics import mean
from collections import Counter
import torch
from learn import Learner,publish,MAX_KL
from distill import start,rows_from,divergence
from paired import schedule,form,ce,monitor
from prior import PENALTY,protect
from measure import control

STEPS=24
LR=2e-5

def batches(old,slots):
    rng=random.Random(35017)
    rows=old['items']
    pending=[]
    counts=Counter()
    for step in range(STEPS):
        ids=[]
        for _ in range(4):
            if not pending:pending=list(range(len(slots)));rng.shuffle(pending)
            j=pending.pop()
            idx=slots[j]
            assert idx==rows[idx]['idx'] and len(rows[idx]['notes'])==2
            ids.append((idx,counts[j]%2))
            counts[j]+=1
        yield [rows[i]['notes'][k]for i,k in ids]

def dot(xs,ys):
    return sum((x.double()*y.double()).sum()for x,y in zip(xs,ys,strict=True))

@torch.no_grad()
def constrain(delta,normal,apply):
    overlap=dot(delta,normal)
    total=dot(normal,normal)
    norm=dot(delta,delta)
    if not all(torch.isfinite(t)for t in (overlap,total,norm)):raise FloatingPointError('nonfinite direction')
    flag=bool(apply and overlap>0 and total>1.e-20)
    out=delta
    if flag:
        coef=float(overlap/total)
        out=[x-b*coef for x,b in zip(delta,normal,strict=True)]
    residual=dot(out,normal)
    if flag:
        assert abs(float(residual))<=1.e-6*math.sqrt(float(total*norm))+1.e-13
    return out,dict(dot=float(overlap),residual=float(residual),blocked=flag,original=math.sqrt(float(norm)),
                   length=math.sqrt(float(dot(out,out))),normal=math.sqrt(float(total)))

def buffer(model):
    return [p.grad.detach().clone()for p in model.params]

def fit(model,tag,slots,old,x,anchors):
    opt=torch.optim.AdamW(model.params,lr=LR,weight_decay=0.,foreach=False)
    start(model,weights('n4'))
    historic=model.probe(anchors)
    origin=start(model,weights('Y'))
    assert divergence(model,anchors,historic)<MAX_KL
    stamp=time.monotonic()
    before=monitor(model,x)
    torch.cuda.reset_peak_memory_stats()
    trail=[];rejects=[];rate=LR
    stream=schedule(x)
    for j,examples in enumerate(batches(old,slots)):
        opt.zero_grad(set_to_none=True)
        keep=next(stream);local=[]
        for pair in keep:
            a,b=form(x,pair,False)[0]
            term=(ce(model,a)+ce(model,b))*.5
            local.append(float(term.detach()))
            (term/len(keep)).backward()
        normal=buffer(model)
        opt.zero_grad(set_to_none=True)
        terms=[]
        for r in examples:
            term=ce(model,r)
            if not torch.isfinite(term):raise FloatingPointError('nonfinite correction')
            (term/len(examples)).backward()
            terms.append(float(term.detach()))
        for i in range((j%4)*4,(j%4+1)*4):
            protect(model,anchors[i],historic[i],PENALTY/4)
        norm=float(torch.nn.utils.clip_grad_norm_(model.params,1.,error_if_nonfinite=True))
        if not norm:break
        saved=[p.detach().clone() for p in model.params]
        optstate=copy.deepcopy(opt.state_dict())
        grad=buffer(model)
        ok=False
        for attempt in range(3):
            if rate<LR/16:break
            for p,g in zip(model.params,grad,strict=True):p.grad=g.clone()
            opt.param_groups[0]['lr']=rate
            opt.step()
            with torch.no_grad():
                displacement=[p-s for p,s in zip(model.params,saved,strict=True)]
                d,info=constrain(displacement,normal,tag in ('R','P'))
                if info['blocked']:
                    for p,s,h in zip(model.params,saved,d,strict=True):p.copy_(s+h)
            if not all(torch.isfinite(p).all() for p in model.params):raise FloatingPointError('nonfinite update')
            kl=divergence(model,anchors,historic)
            if kl<=MAX_KL:
                trail.append(dict(step=j+1,batch=mean(terms),new=mean(local),kl=kl,norm=norm,rate=rate,
                              tokens=sum(len(r['y'])for r in examples),**info))
                ok=True
                break
            rejects.append(dict(step=j+1,rate=rate,kl=kl))
            with torch.no_grad():
                for p,v in zip(model.params,saved,strict=True):p.copy_(v)
            opt.load_state_dict(copy.deepcopy(optstate))
            rate*=.5
        if not ok:break
        if j==0 or j%8==7:log('fit',tag,len(trail),mean(terms),kl,info['dot'])
    opt.zero_grad(set_to_none=True)
    last=divergence(model,anchors,historic)
    assert last<=MAX_KL
    after=monitor(model,x)
    params=model.snapshot()
    changes=sum(not torch.equal(v.bfloat16(),origin['params'][key].bfloat16())for key,v in params.items())
    stats=dict(before=before,after=after,history=trail,rejected=rejects,updates=len(trail),changes=changes,
               commands=4*len(trail),old_kl=last,blocked=sum(t['blocked']for t in trail),
               seconds=time.monotonic()-stamp,reserved_mib=round(torch.cuda.max_memory_reserved()/1048576))
    publish(dict(dst=weights(tag)),dict(params=params,optimizer=origin['optimizer']),stats)
    log('done',tag,len(trail),changes,stats['blocked'])

def main():
    from transformers import AutoModelForCausalLM
    assert not Path('sealed').exists() and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.30,0)
    torch.use_deterministic_algorithms(True)
    net=AutoModelForCausalLM.from_pretrained('./model',local_files_only=True,torch_dtype=torch.bfloat16,
          attn_implementation='sdpa').to('cuda:0')
    model=Learner(net)
    x=read(out('inputs'))
    old=read(out('teachers'))
    info=read(out('chosen'))
    assert info['ready'] and len(old['items'])==40 and len(x['edges'])==43
    anchors=rows_from(out('anchors'))
    assert len(anchors)==16
    random_ids=control(info,old['items'])
    assert len(random_ids)==len(info['use'])
    save(out('shuffle'),random_ids)
    for tag in ('R','L','P'):
        if not (Path(weights(tag))/'stats.json').exists():
            pool=random_ids if tag=='R' else info['use']
            fit(model,tag,pool,old,x,anchors)

if __name__=='__main__':main()
