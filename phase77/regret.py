"""Rebuild all teacher targets without each evaluating fold, including the neighbour store."""
from plan77 import stage,measure,policy
import sys
import torch
sys.path.insert(0,str(stage(69)))
from multiview import ALPHABET,menu
from transfer import Bank,code,reconstruct,fit,Job,Direct,brief,prompt,initial_scores
from catalog import menu as bank_menu,ALPHABET as BANK
from policy import heads


def models(blocks,dropped=None):
    teacher=Bank()
    short=[]
    for b in blocks:
        which=b["fold"]!=dropped if dropped is not None else slice(None)
        teacher.add(b["long"][which],b["mask"][which],b["scores"][which])
        short.append(b["short"][which])
    labels=reconstruct(teacher,len(blocks)-1)[0]
    target=code(labels,teacher.mask.shape[1])
    return dict(long=fit(teacher.x,target),short=fit(torch.cat(short),target))


def paired(blocks,w,k):
    idx=[b["fold"]==k for b in blocks]
    def gather(key):
        return torch.cat([b[key][i] for b,i in zip(blocks,idx,strict=True)])
    mask=gather("mask")
    short=gather("short")@w["short"]
    best=(gather("long")@w["long"]).argmax(1)
    chosen=short.argmax(1)
    top=short.topk(2,dim=1).values
    order=(top[:,0]-top[:,1]).argsort(stable=True)
    ok=mask.gather(1,torch.stack([best,chosen],1))
    return ok[order].tolist()


def crossfit(blocks):
    w=models(blocks)
    held=[]
    inside=[]
    for k in range(4):
        held.append(paired(blocks,models(blocks,k),k))
        inside.append(paired(blocks,w,k))
    details=dict(held=measure(held),inside=measure(inside))
    return w,policy(details),details


def load(t,world,b,table,device):
    # Use the original blocks without re-packing model inputs.
    if world=="bank":
        files=[stage(60)/f"block{t}.pt",stage(64)/f"short{t}.pt"]
        key="receipt"
    else:
        files=[stage(69)/f"record{t}_{role}.pt" for role in ("long","short")]
        key=world
    a,s=[torch.load(f,map_location=device,weights_only=True) for f in files]
    mask=torch.tensor([r[key] for r in b],device=device)[:,None]==torch.tensor(table,device=device)[None]
    assert mask.shape==(len(b),len(table)) and (mask.sum(1)==(7 if world=="bank" else 15)).all()
    assert a["x"].shape==s["x"].shape==(len(b),2048)
    return dict(long=a["x"],short=s["x"],scores=a["v"],mask=mask,
                fold=torch.arange(len(b),device=device)%4),a["y"].tolist()


def assign(job,alphabet):
    from vllm import SamplingParams
    model=job.model
    ids=[model.tok.encode(c,add_special_tokens=False) for c in alphabet]
    assert all(len(y)==1 for y in ids)
    model.options=[a[0] for a in ids]
    assert len(set(model.options))==len(alphabet)
    assert [model.tok.decode([v]) for v in model.options]==list(alphabet)
    model.params=SamplingParams(temperature=0,max_tokens=1,allowed_token_ids=model.options)
    model.head=(model.norm.weight.detach().clone(),model.root.lm_head.weight.detach()[model.options].clone())
    job.u,job.b=heads(model.head)
    job.alphabet=alphabet
