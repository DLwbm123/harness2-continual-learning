"""Local alternatives at the same three archived parameter states, each independent of the others."""
import os,time
from pathlib import Path
from collections import Counter
from math import isclose,isfinite
import torch
from common import OUT,config,load,save,stamp,policy,BUDGET,T
from reference import (snapshot,restore,initialize,export,old_logp,gradients,groups,forward,divergence)
from geometry import project
from bank import rebuild,ACTIVE

def flatten(seq):return torch.cat([v.detach().view(-1) for v in seq])
def unflatten(vec,params):
    return [p.to(w.dtype).reshape(w.shape) for p,w in zip(vec.split([x.numel() for x in params]),params,strict=True)]

def vector(m,rows):
    for p in m.params:p.grad=None
    result=gradients(m,rows)
    assert all(p.grad is not None for p in m.params)
    v=flatten([p.grad for p in m.params])
    assert torch.isfinite(v).all()
    return v,result

@torch.no_grad()
def losses(m,rows):
    from weighting import weights
    total=[0.,0.]
    for b in groups(rows):
        if not any(r['adv'] for r in b):continue
        logits,target=forward(m,b)
        index=torch.arange(len(target),device=target.device)
        selected=(logits/T).log_softmax(-1)[index,target]
        for r,v in zip(b,selected.split([len(x['raw']) for x in b]),strict=True):
            total[r['i']//4]-=float(v.mean())*r['adv']/len(rows)
    assert all(map(isfinite,total))
    return total

@torch.no_grad()
def measure(m,views):
    rows=[]
    for n,pair in enumerate(views):
        for v,p in enumerate(pair):
            for side,tail in enumerate(p['cmd']):
                prefix=p['prefix']
                rows.append(dict(ids=prefix+tail,start=len(prefix),raw=[0.]*len(tail),key=(n,v,side)))
    values={}
    for b in groups(rows):
        logits,y=forward(m,b)
        idx=torch.arange(len(y),device=y.device)
        logp=logits.log_softmax(-1)[idx,y]
        for row,s in zip(b,logp.split([len(r['raw']) for r in b]),strict=True):
            assert torch.isfinite(s).all()
            values[row['key']]=float(s.mean())
    return [[values[i,v,0]-values[i,v,1] for v in range(2)] for i in range(len(views))]

def prepare(m,j,rows,obs):
    start=snapshot(m)
    x=flatten(start)
    saved=torch.load(OUT/f'entry1.{j+1}'/'state.pt',map_location='cpu',weights_only=True)
    joint=flatten([v.to(x.device) for v in saved])
    assert math_check(joint,x,obs['change_norm'])
    m.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    m.net.train()
    scene=[]
    for k in (0,1):
        partial=[dict(r,adv=r['adv'] if r['i']//4==k else 0.) for r in rows]
        if any(r['adv'] for r in partial):g,_=vector(m,partial)
        else:g=torch.zeros_like(x)
        scene.append(g)
    gr,check=vector(m,rows)
    size=float(gr.norm())
    assert size>0 and math_check(shadow=gr,anchor=torch.zeros_like(x),target=obs['aux']['rl_norm'],rtol=.02)
    error=float((scene[0]+scene[1]-gr).norm()/size)
    assert error<=.05
    opt=torch.optim.AdamW(m.params,lr=.0003,weight_decay=0.)
    torch.nn.utils.clip_grad_norm_(m.params,1.,error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
    m.net.eval()
    local=x+(flatten(snapshot(m))-x)*(.5**obs['halvings'])
    restore(m,start)
    delta=joint-local
    assert math_check(joint,local,obs['aux']['shadow_change'],rtol=.04)
    radius=float((local-x).norm())
    u,n=project(delta,scene,radius)
    trial=[local,joint,(local.double()+u).float(),(local.double()+n).float()]
    metadata=[]
    for z in trial:
        extra=z-local
        item=dict(length=float((z-x).norm()),extra=float(extra.norm()),
                  difference_from_local=int((z.bfloat16()!=local.bfloat16()).sum()),
                  inner=[float(g.double()@extra.double()) for g in scene])
        metadata.append(item)
    assert max(metadata[2]['inner'])<1.e-7
    assert abs(metadata[2]['extra']-metadata[3]['extra'])<1.e-6
    assert metadata[2]['extra']<=radius+1.e-6
    details=dict(matrices=metadata,main_norm=size,component_norms=[float(v.norm()) for v in scene],
                 relative_error=error,basis_changed=int((trial[2].bfloat16()!=trial[3].bfloat16()).sum()),
                 logp=check)
    return [unflatten(z,start) for z in trial],details

def math_check(shadow,anchor,target,rtol=1.e-4):
    return isclose(float((shadow-anchor).norm()),target,rel_tol=rtol,abs_tol=1.e-7)

def main():
    from agent import Agent
    from admit import wait_for_room
    slot,j,f=config()
    assert j in ACTIVE and os.environ['ARM']=='1' and j==f
    start=time.time()
    master=OUT/f'readout.{j}'
    bank,teach,counts=rebuild()
    rows=load(OUT/f'1.{j}.rows')
    past=load(OUT/f'1.{j}.update')
    assert len(teach[j])==past['used'] and past['update']
    wait_for_room(BUDGET)
    torch.cuda.set_per_process_memory_fraction(.30,0)
    m=Agent()
    initialize(m,slot,j)
    m.net.eval()
    probe=[rows[i] for i in sorted({0,len(rows)//2,len(rows)-1})]
    ref=old_logp(m,probe)
    before=losses(m,rows)
    trials,details=prepare(m,j,rows,past)
    assert abs(sum(before)-details['logp']['loss'])<1.e-4
    read=[]
    for a,params in enumerate(trials):
        restore(m,params)
        kl=divergence(m,probe,ref)
        assert kl['mean_kl']<=.02
        report=dict(response=kl,losses=losses(m,rows),train=measure(m,teach[j]),
                    other=measure(m,[s['views'] for s in bank]))
        read.append(report)
        export(m,OUT/f'point{j}.{a}')
        stamp('sealed',j,a,kl['mean_kl'])
    rec=dict(stage=j,counts=counts,details=details,read=read,old_losses=before,
             reserved_mib=round(torch.cuda.max_memory_reserved()/1048576),seconds=time.time()-start)
    save(master,rec)
    stamp('read',j,counts,details['relative_error'])

if __name__=='__main__':main()
