"""A sampled-policy update. The trajectory term is unchanged.
Only the command suffix gets a supplemental short-horizon return.
There is one optimizer step per fresh batch. No stale-logit update.
"""
if __name__=='__main__':import devices
import json,math
from pathlib import Path
import torch
from learn import Learner,episodes,run
from credits import attach,annotate

def prepare(groups,tok,mode,seed):
    kind,order={'live':('live','real'),'permute':('live','shuffle'),
                'noF':('noF','real'),'off':('live','off')}[mode]
    traces={q:[attach(ep,tok)for ep in g]for q,g in groups.items()}
    annotate(traces,order,seed,kind)
    return traces

def backwards(model,row,standard,extra,n):
    if not standard and not extra:return
    assert 0<=n<=len(row['y']) and (n or extra==0.)
    h=model.hidden(row,'p')
    y=torch.tensor(row['y'],device=h.device)
    assert len(h)==len(y)
    dh=torch.empty_like(h)
    weight=torch.full((len(y),),standard,dtype=torch.float32,device=h.device)
    if extra:weight[-n:]+=extra
    for start in range(0,len(y),64):
        sl=slice(start,start+64)
        leaf=h[sl].detach().requires_grad_(True)
        lp=model.logp(leaf).gather(1,y[sl,None]).squeeze(1)
        dh[sl]=torch.autograd.grad(-(lp*weight[sl]).sum(),leaf)[0]
    h.backward(dh)

def gradient(model,group,examples):
    assert len(group)==len(examples)==4
    model.net.zero_grad(set_to_none=True)
    for ep,records in zip(group,examples,strict=True):
        seq=ep['rows']
        n=sum(len(r['y'])for r in seq)
        for row,z in zip(seq,(r for r in records if r['aligned']),strict=True):
            k=z['length']
            assert n==z['reply_total'] and len(seq)==z['rows'] and len(row['y'])==z['reply']
            base=ep['adv']/(4*n)
            extra=z['aux']/(4*len(seq)*k)if k else 0.
            backwards(model,row,base,extra,k)
    g=torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()for p in model.params]).detach()
    model.net.zero_grad(set_to_none=True)
    if not torch.isfinite(g).all():raise FloatingPointError('nonfinite update')
    return g

class Online(Learner):
    def __init__(self,net,tok):
        super().__init__(net)
        self.tok=tok

    def direction(self,job):
        if job['mode']=='plain':return super().direction(job)
        groups=episodes(job['data'])
        assert len(groups)==9
        batches=prepare(groups,self.tok,job['mode'],job['seed'])
        total=torch.zeros_like(torch.nn.utils.parameters_to_vector(self.params).detach())
        probes=[];selected=groups_active=groups_local=additional=count=bad=eligible=tokens=0
        for q,group in sorted(groups.items()):
            probes.extend([r for ep in group for r in ep['rows']][:1])
            active=any(ep['adv'] and ep['rows']for ep in group)
            data=[x for trace in batches[q]for x in trace if x['aligned']]
            n=sum(abs(v['aux'])>1.e-10 for v in data)
            eligible+=len(data)
            groups_active+=int(bool(active))
            groups_local+=int(n>0)
            additional+=int(bool(n) and not active)
            selected+=n
            count+=sum(x['length'] for x in data)
            bad+=sum(not x['length']for x in data)
            tokens+=sum(x['reply']for x in data)
            total.add_(gradient(self,group,batches[q]))
        if bad>0 or len(probes)!=9:raise ValueError('misaligned command or empty group')
        total.div_(len(groups))
        norm=float(total.norm())
        if not math.isfinite(norm):raise FloatingPointError('nonfinite norm')
        return total,probes,dict(mode=job['mode'],questions=len(groups),active=groups_active,
             tokens=tokens,norm=norm,decisions=eligible,commands=count,nonzero=selected,
             auxiliary_groups=groups_local,added_groups=additional,misaligned=bad)

def main():
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM
    assert not Path('sealed').exists() and torch.cuda.device_count()==1
    jobs=json.loads(Path('request.json').read_text())['jobs']
    torch.cuda.set_per_process_memory_fraction(.30,0)
    net=AutoModelForCausalLM.from_pretrained('./model',local_files_only=True,torch_dtype=torch.bfloat16,
             attn_implementation='sdpa').to('cuda:0')
    assert net.config.model_type=='qwen3'and net.config.hidden_size==2560
    run(Online(net,Tokenizer.from_file('model/tokenizer.json')),jobs)
if __name__=='__main__':main()

