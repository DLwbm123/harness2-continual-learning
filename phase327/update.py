"""At a common checkpoint, calculate one ordinary gradient and two matched auxiliary gradients."""
from collections import Counter
from pathlib import Path
from math import isfinite,isclose
import os,time
import torch
from common import BUDGET,OUT,T,load,save,stamp
from bank import batches,pack,evidence,pairs_from
from reference import snapshot,restore,initialize,groups,forward,gradients,old_logp,divergence,export

def flat(values):return torch.cat([x.detach().reshape(-1) for x in values])
def elements(x,params):return [v.reshape_as(w) for v,w in zip(x.split([p.numel() for p in params]),params,strict=True)]
def vector(m):
    assert all(p.grad is not None for p in m.params)
    g=flat([p.grad for p in m.params])
    assert torch.isfinite(g).all() and float(g.norm())>0
    return g

def paired(m,packed,back=False):
    """Differentiate the frozen-reference logistic objective once at its reference point."""
    counts=Counter(p['scene'] for p in packed)
    assert 0<len(counts)<=12 and 0<min(counts.values())<=max(counts.values())<=16
    out=[]
    for p in packed:
        gaps=0.
        denom=sum(p['lengths'])/2.
        assert denom>0 and p['w']>0
        scale=p['w']/(12*counts[p['scene']])
        for sign,ids in zip((1.,-1.),p['ids'],strict=True):
            for start in range(p['start'],len(ids),320):
                end=min(start+320,len(ids))
                row=dict(ids=ids[:end],start=start,raw=[0.]*(end-start))
                logits,target=forward(m,[row])
                score=(logits/T).log_softmax(-1)[torch.arange(len(target),device=target.device),target].sum()
                assert torch.isfinite(score)
                gaps+=float(score.detach())*sign/denom
                if back:(score*(-.5*sign*scale/denom)).backward()
                del logits,score
        out.append(gaps)
    return out

def train(m,rows,views):
    assert len(views)==2 and all(rows)
    assert [(p['i'],p['w']) for p in views[0]]==[(p['i'],p['w']) for p in views[1]]
    init=snapshot(m)
    x=flat(init)
    probes=[rows[i] for i in sorted({0,len(rows)//2,len(rows)-1})]
    m.net.eval()
    ref=old_logp(m,probes)
    assert m.net.config.attention_dropout==0
    m.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    m.net.train()
    m.net.zero_grad(set_to_none=True)
    audit=gradients(m,rows)
    main=vector(m)
    norm=float(main.norm())
    assert norm>0 and isfinite(norm)
    stamp('ordinary',len(rows),norm)
    info=[]
    directions=[main]
    for q in views:
        m.net.zero_grad(set_to_none=True)
        scores=paired(m,q,True)
        extra=vector(m)
        size=float(extra.norm())
        ratio=.5*norm/size
        combined=main+ratio*extra
        assert isclose(float((combined-main).norm())/norm,.5,abs_tol=1.e-5)
        directions.append(combined)
        info.append(dict(raw=size,scale=ratio,cos=float(main@extra)/(norm*size),
                    cos_combined=float(main@combined)/(norm*float(combined.norm())),
                    flips=int(((combined*main)<0).sum()),before=scores,
                    suffix_tokens=sum(sum(p['lengths']) for p in q),
                    common_tokens=sum(p['common'] for p in q)))
    m.net.zero_grad(set_to_none=True)
    candidates=[]
    for g in directions:
        restore(m,init)
        optimizer=torch.optim.AdamW(m.params,lr=.0003,weight_decay=0.)
        for p,v in zip(m.params,elements(g,m.params),strict=True):p.grad=v.clone()
        torch.nn.utils.clip_grad_norm_(m.params,1.,error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        candidates.append(flat(snapshot(m)))
        del optimizer
    m.net.eval()
    for j in range(5):
        trials=[x+(y-x)*(.5**j) for y in candidates]
        diagnostics=[]
        for v in trials:
            restore(m,elements(v,m.params))
            diagnostics.append(divergence(m,probes,ref))
        if max(z['mean_kl'] for z in diagnostics)<=.02:break
    else:raise RuntimeError('response KL threshold')
    changes=[]
    with torch.no_grad():
        for a,v in enumerate(trials):
            restore(m,elements(v,m.params))
            changed=[int((v.bfloat16()!=w.bfloat16()).sum()) for w in ([x]+trials[:a])]
            assert all(vv>0 for vv in changed)
            changes.append(dict(response=diagnostics[a],length=float((v-x).norm()),export_diff=changed,
                                from_R=float((v-trials[0]).norm()),review=[paired(m,vv) for vv in views]))
    restore(m,init)
    return trials,dict(audit=audit,ordinary_norm=norm,aux=info,arms=changes,halvings=j)

def main():
    from tokenizers import Tokenizer
    from agent import Agent
    from admit import wait_for_room
    slot=os.environ['SLOT']
    assert slot=='5' and torch.cuda.device_count()==1
    start=time.time()
    tok=Tokenizer.from_file('model/tokenizer.json')
    bank,rows,cost=batches(False,tok)
    raw=load(OUT/'results')
    assert raw==evidence(bank)
    teach=pairs_from(bank,raw)
    assert sum(abs(r['adv'])>1.e-7 for r in rows)==cost['nonzero']>0
    views=[[pack(c,p,tok,full) for c,p in teach] for full in (False,True)]
    wait_for_room(BUDGET)
    torch.cuda.set_per_process_memory_fraction(.30,0)
    m=Agent()
    initialize(m,slot,1)
    models,report=train(m,rows,views)
    for j,v in enumerate(models,1):
        restore(m,elements(v,m.params))
        export(m,OUT/f'point{j}')
    report.update(seconds=time.time()-start,peak_mib=round(torch.cuda.max_memory_reserved()/1048576))
    save(OUT/'contrast',report)
    stamp('exported',report['halvings'],report['peak_mib'])

if __name__=='__main__':main()
