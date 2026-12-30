"""Learn the two commands of a verified transition, preserving the original test interface."""
from io328 import *
if __name__=='__main__':import devices
import torch
import copy,math,random
from collections import Counter
from statistics import mean
from learn import Learner,publish,MAX_KL
from distill import start,rows_from,divergence
from prior import PENALTY,LR,protect

STEPS=96
BATCH=4

def schedule(data):
    rng=random.Random(34641)
    edges=data['edges']
    rows=data['rows']
    by={}
    for i,z in enumerate(edges):by.setdefault(z['q'],[]).append(i)
    qs=[];wait={q:[] for q in by};unused={};seen=Counter()
    def draw(node):
        pile=unused.setdefault(node,[])
        if not pile:
            pile.extend(range(len(rows[node]['pool'])));rng.shuffle(pile)
        return pile.pop()
    for _ in range(STEPS):
        batch=[]
        for j in range(BATCH):
            if not qs:qs=sorted(by);rng.shuffle(qs)
            q=qs.pop()
            if not wait[q]:wait[q]=list(by[q]);rng.shuffle(wait[q])
            i=wait[q].pop()
            a,b=edges[i]['left'],edges[i]['right']
            seen[i]+=1
            batch.append((i,draw(a),draw(b),seen[i]%2==1))
        yield batch

def form(data,item,share):
    i,m,n,_=item
    edge=data['edges'][i]
    a,b=data['rows'][edge['left']],data['rows'][edge['right']]
    u=a['pool'][m];v=u if share else b['pool'][n]
    rows=[dict(p=s['p']+w['reason'],y=edge[k+'_ids']) for s,w,k in ((a,u,'a'),(b,v,'b'))]
    assert all(t['p'] and t['y'] and len(t['p'])+len(t['y'])<=20480 for t in rows)
    return rows,int(not u['valid'])+int(not v['valid'])

def ce(model,row):
    h=model.hidden(row,'p')
    ids=torch.tensor(row['y'],device=h.device)
    return -model.logp(h).gather(1,ids[:,None]).mean()

def combine(a,b,pair):
    if pair:return torch.logaddexp(a,b)-math.log(2.)
    return (a+b)/2

@torch.no_grad()
def monitor(model,data):
    ans={}
    for carry in (False,True):
        raw=[]
        for i in range(len(data['edges'])):
            examples,_=form(data,(i,0,0,False),carry)
            raw.append([float(ce(model,row)) for row in examples])
        ans['carry' if carry else 'own']=dict(first=mean(u[0] for u in raw),second=mean(u[1] for u in raw),
                                  worst=mean(max(u) for u in raw))
    return ans

def fit(model,tag,data,anchors):
    t=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    src=start(model,weights('n4'))
    reference=model.probe(anchors)
    opt=torch.optim.AdamW(model.params,lr=LR,weight_decay=0.,foreach=False)
    before=monitor(model,data)
    rate=LR
    stats=[];rejects=[];exposure=Counter()
    for step,batch in enumerate(schedule(data)):
        opt.zero_grad(set_to_none=True)
        metric=[];bad=share=tokens=0
        for w in batch:
            flag=(tag=='X' and w[3])
            rows,invalid=form(data,w,flag)
            bad+=invalid;share+=int(flag);tokens+=sum(len(a['y']) for a in rows)
            val=combine(ce(model,rows[0]),ce(model,rows[1]),tag=='X')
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
    after=monitor(model,data)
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
    assert not Path('sealed').exists() and torch.cuda.device_count()==1 and MAX_KL==.02
    assert read(out('coverage'))['ready']
    torch.cuda.set_per_process_memory_fraction(.30,0)
    net=AutoModelForCausalLM.from_pretrained('./model',local_files_only=True,torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').to('cuda:0')
    model=Learner(net)
    data=read(out('inputs'))
    anchors=rows_from(out('anchors'))
    assert len(data['edges'])==43 and len(anchors)==16
    for tag in ('I','X'):
        if not (Path(weights(tag))/'stats.json').is_file():fit(model,tag,data,anchors)

if __name__=='__main__':main()
