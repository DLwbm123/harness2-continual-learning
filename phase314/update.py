"""One command-weighted policy update per stage, in a sampler-free process."""
from pathlib import Path
import math
import time
import torch
from common import OUT,T,BUDGET,load,save,tag,config,policy,stamp

def keys():
    return [f'base_model.model.model.layers.{i}.self_attn.{mod}_proj.lora_{factor}.weight'
            for i in range(28,36) for mod in ('q','v') for factor in ('A','B')]

@torch.no_grad()
def snapshot(m):
    return [p.detach().clone() for p in m.params]

@torch.no_grad()
def restore(m,values):
    for p,q in zip(m.params,values,strict=True):
        assert p.shape==q.shape and torch.isfinite(q).all()
        p.copy_(q)

def initialize(m,device,stage):
    from safetensors.torch import load_file
    from agent import Update
    actual=[]
    for name,mod in m.net.named_modules():
        if not isinstance(mod,Update):continue
        for letter,p in zip('AB',(mod.left,mod.right),strict=True):
            assert p is m.params[len(actual)] and p.dtype==torch.float32
            actual.append('base_model.model.'+name+'.lora_'+letter+'.weight')
    assert actual==keys() and sum(x.numel() for x in m.params)==851968
    path=policy(device,stage)
    if stage:restore(m,torch.load(path/'state.pt',map_location='cpu',weights_only=True))
    packed=load_file(path/'adapter_model.safetensors')
    assert set(packed)==set(actual)
    for i,(p,k) in enumerate(zip(m.params,actual,strict=True)):
        v=p.detach().cpu().bfloat16()
        if not stage and i%2==0:continue   # Multiplying by B=0 erases the input basis.
        assert torch.equal(v,packed[k])
        if not stage:assert not v.count_nonzero()

def export(m,path):
    from safetensors.torch import save_file
    path.mkdir(exist_ok=True)
    cfg=load(Path('entryB/adapter_config.json'))
    assert cfg['lora_alpha']==16 and cfg['r']==8
    save(path/'adapter_config.json',cfg)
    params=[p.detach().cpu().contiguous() for p in m.params]
    assert all(torch.isfinite(p).all() for p in params)
    packed={k:p.bfloat16() for k,p in zip(keys(),params,strict=True)}
    save_file(packed,str(path/'adapter_model.safetensors'))
    torch.save(params,path/'state.pt')

def groups(rows):
    batch=[]
    for r in sorted(rows,key=lambda q:len(q['ids'])):
        n=len(r['ids'])
        assert 0<r['start']<n<=6144 and len(r['raw'])==n-r['start']
        if batch and (len(batch)>=4 or (len(batch)+1)*n>3072):
            yield batch
            batch=[]
        batch.append(r)
    if batch:yield batch

def forward(m,batch):
    """Causal next-token rows only. Avoid a vocabulary projection at every prompt position."""
    n=max(len(r['ids']) for r in batch)-1
    device=m.params[0].device
    ix=torch.full((len(batch),n),m.token.pad_token_id,device=device,dtype=torch.long)
    lens=[]
    bi=[]
    loc=[]
    target=[]
    for i,r in enumerate(batch):
        L=len(r['ids'])-1
        ix[i,:L]=torch.tensor(r['ids'][:-1],device=device)
        lens.append(L)
        bi.extend([i]*len(r['raw']))
        loc.extend(range(r['start']-1,L))
        target.extend(r['ids'][r['start']:])
    mask=torch.arange(n,device=device)[None,:]<torch.tensor(lens,device=device)[:,None]
    h=m.net.model(input_ids=ix,attention_mask=mask.long(),use_cache=False).last_hidden_state
    logits=m.net.lm_head(h[bi,loc]).float()
    assert len(target)==logits.shape[0]
    return logits,torch.tensor(target,device=device)

@torch.no_grad()
def old_logp(m,rows):
    return [(forward(m,b)[0]/T).log_softmax(-1).cpu() for b in groups(rows)]

@torch.no_grad()
def divergence(m,rows,old):
    if not rows:return None
    total=0.
    flipped=0
    n=0
    for a,b in zip(old,groups(rows),strict=True):
        logits,_=forward(m,b)
        new=(logits/T).log_softmax(-1)
        a=a.to(new.device)
        kl=(a.exp()*(a-new)).sum(-1)
        assert torch.isfinite(kl).all() and kl.min()>=-1e-4
        total+=float(kl.sum())
        flipped+=int((a.argmax(1)!=new.argmax(1)).sum())
        n+=len(kl)
    return dict(tokens=n,mean_kl=max(0.,total/n),flips=flipped)

@torch.no_grad()
def carry_test(m,rows):
    use=[r for r in rows if r['t']==0]
    if not use:return None
    saved=snapshot(m)
    try:
        for p in m.params[1::2]:p.zero_()
        ref=old_logp(m,use)
    finally:restore(m,saved)
    return divergence(m,use,ref)

def gradients(m,rows):
    """Report disagreement before applying any optimizer step. Logits are unscaled for that audit."""
    errors=[]
    loss=0.
    for batch in groups(rows):
        logits,target=forward(m,batch)
        idx=torch.arange(len(target),device=target.device)
        raw=torch.tensor([x for r in batch for x in r['raw']],device=target.device)
        with torch.no_grad():
            selected=logits.log_softmax(-1)[idx,target]
            errors.append((selected-raw).abs().cpu())
        weights=torch.tensor([r['adv'] for r in batch for _ in r['raw']],device=target.device)
        objective=-(weights*(logits/T).log_softmax(-1)[idx,target]).sum()/len(rows)
        if torch.is_grad_enabled() and weights.any():objective.backward()
        loss+=float(objective.detach())
        del logits,objective
    e=torch.cat(errors)
    mean,peak=float(e.mean()),float(e.max())
    stamp('token audit',len(e),mean,peak)
    if not (mean<=.15 and peak<=1.5 and math.isfinite(loss)):raise RuntimeError('probability audit failed')
    return dict(error_mean=mean,error_max=peak,loss=loss)

def train(m,rows,stage):
    m.net.eval()
    record=dict(active=sum(abs(r['adv'])>1e-7 for r in rows),update=False)
    if stage:record['carry']=carry_test(m,rows)
    if not record['active']:
        if rows:
            with torch.no_grad():record.update(gradients(m,rows))
        return record
    probe=[rows[i] for i in sorted({0,len(rows)//2,len(rows)-1})]
    ref=old_logp(m,probe)
    start=snapshot(m)
    opt=torch.optim.AdamW(m.params,lr=.0003,weight_decay=0.)
    assert m.net.config.attention_dropout==0
    m.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    m.net.train()
    opt.zero_grad(set_to_none=True)
    record.update(gradients(m,rows))
    norm=float(torch.nn.utils.clip_grad_norm_(m.params,1.,error_if_nonfinite=True))
    if norm<=0:raise RuntimeError('zero gradient')
    opt.step()
    opt.zero_grad(set_to_none=True)
    m.net.eval()
    candidate=snapshot(m)
    for j in range(5):
        if j:restore(m,[a+(b-a)*(.5**j) for a,b in zip(start,candidate,strict=True)])
        action=divergence(m,probe,ref)
        if action['mean_kl']<=.02:break
    else:raise RuntimeError('response limit exceeded')
    current=snapshot(m)
    delta=math.sqrt(sum(float((a-b).square().sum()) for a,b in zip(start,current,strict=True)))
    altered=sum(not torch.equal(a.bfloat16(),b.bfloat16()) for a,b in zip(start,current,strict=True))
    if not (0<delta<math.inf and altered):raise RuntimeError('no exported change')
    record.update(update=True,norm=norm,change_norm=delta,changed_tensors=altered,halvings=j,response=action)
    return record

def main():
    started=time.time()
    from admit import wait_for_room
    from agent import Agent
    device,stage,family=config()
    key=tag(device,stage)
    log=load(OUT/(key+'.sample'))
    rows=load(OUT/(key+'.rows'))
    assert log['family']==family and log['stage']==stage and len(rows)==log['stats']['eligible']
    wait_for_room(BUDGET)
    assert torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.40,0)
    model=Agent()
    initialize(model,device,stage)
    record=train(model,rows,stage)
    assert record['active']==log['stats']['nonzero']
    export(model,policy(device,stage+1))
    record.update(stage=stage,family=family,seconds=time.time()-started,
                  reserved_mib=round(torch.cuda.max_memory_reserved()/1048576))
    save(OUT/(key+'.update'),record)
    stamp('updated',record)

if __name__=='__main__':main()
