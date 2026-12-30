"""Auxiliary prediction only. Never export over the frozen action model."""
from io328 import *
import devices
import torch,random,math
from transformers import AutoModelForCausalLM,AutoTokenizer
from learn import Learner,publish
from distill import start,nll
from goals import prompt

def train():
    assert not Path('sealed').exists() and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.30,0)
    tok=AutoTokenizer.from_pretrained('./model',local_files_only=True)
    sets=[{},{}]
    rows=[]
    for d in read(out('examples')):
        p=tok.encode(prompt(tok,d['goal'],d['steps']),add_special_tokens=False)
        y=tok.encode(d['text'],add_special_tokens=False)+[tok.eos_token_id]
        assert len(y)<32
        r=dict(p=p,y=y)
        sets[int(d['text']=='KEEP')].setdefault(d['q'],[]).append(r)
        rows.append(r)
    for group in sets:
        for subset in group.values():
            for r in subset:r['w']=.5/len(group)/len(subset)
    net=AutoModelForCausalLM.from_pretrained('./model',local_files_only=True,
                     torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda:0')
    model=Learner(net)
    origin=start(model,weights('r3'))
    opt=torch.optim.AdamW(model.params,lr=6e-4,weight_decay=0.,foreach=False)
    rng=random.Random(33441)
    history=[nll(model,rows)]
    nt=0
    for i in range(48):
        opt.zero_grad(set_to_none=True)
        for group in sets:
            questions=sorted(group)
            for _ in range(6):
                r=rng.choice(group[rng.choice(questions)])
                model.backward_row(r,'plain',1./12/len(r['y']))
                nt+=len(r['y'])
        norm=float(torch.nn.utils.clip_grad_norm_(model.params,1.,error_if_nonfinite=True))
        opt.step()
        if (i+1)%12==0:
            history.append(nll(model,rows))
            log('learned',i+1,history[-1],norm)
    v=model.snapshot()
    assert all(torch.isfinite(t).all() for t in v.values())
    stats=dict(updates=48,loss=history,tokens=nt,n=len(rows),positive=sum(map(len,sets[0].values())),
               questions=list(map(len,sets)),reserved_mib=round(torch.cuda.max_memory_reserved()/1048576),
               changed_tensors=sum(not torch.equal(t.bfloat16(),origin['params'][k].bfloat16()) for k,t in v.items()))
    publish(dict(dst=weights('l')),dict(params=v,optimizer=opt.state_dict()),stats)

if __name__=='__main__':train()
