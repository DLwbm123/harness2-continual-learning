"""The model receives one local text. Neither condition uses latent memberships."""
import json
import random
import time
from bulletins import HERE,Prefix,partition
import torch
import torch.nn.functional as F
from engine import Native
from adapter import ExpertDelta,logits,select


def fit(mode,groups,features):
    torch.manual_seed(380)
    rng=random.Random(380)
    model=ExpertDelta().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    cursor,buf,steps=0,[],0
    history=[]
    for group in groups:
        fresh=[(cursor+k,int(not x[mode])) for k,x in enumerate(group) if x[mode] is not None]
        cursor+=len(group)
        if fresh:
            ix,y=zip(*(fresh+rng.sample(buf,min(len(buf),48))))
            batch=select(features[0],list(ix))
            target=torch.tensor(y,device="cuda")
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                z=logits(batch,features[1],model)
                loss=F.cross_entropy(z,target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
                opt.step()
                steps+=1
            buf.extend(fresh)
        if cursor in (864,1728):
            fname=HERE/f"{mode}-{cursor}.pt"
            torch.save(model.state_dict(),fname)
            history.append(dict(at=cursor,labels=len(buf),positive=sum(y==0 for _,y in buf),steps=steps))
    assert cursor==1728 and len(history)==2
    return history


def run():
    start=time.time()
    train=list(partition(0,18))
    source=[r["prompt"] for g in train for r in g]
    # Remove observation fields before constructing the validation packets.
    val=[{k:r[k] for k in ("index","cycle","site","form","prompt")} for g in partition(18,45) for r in g]
    prompts=[r.pop("prompt") for r in val]
    assert len(val)==2592
    model=Native(answers=("true","false"))
    model.tok=Prefix(model.tok)
    train_features,_,_=model.collect(source,progress=1024)
    ntrain=sum(len(model.tok.apply_chat_template([dict(role="user",content=p)],tokenize=True,
                                                 add_generation_prompt=True)) for p in source)
    nval=sum(len(model.tok.apply_chat_template([dict(role="user",content=p)],tokenize=True,
                                               add_generation_prompt=True)) for p in prompts)
    meta={"ntrain":len(source),"nval":len(val),"input_train":ntrain,"input_per_validation":nval,
          "active_experts":int(train_features[2].unique().numel())}
    for mode in ("naive","identified"):
        meta[mode]=fit(mode,train,(train_features,model.head))
    for name in ("frozen","naive-864","identified-864","naive-1728","identified-1728"):
        print("validation",name,flush=True)
        adapter=None
        if name!="frozen":
            adapter=ExpertDelta().cuda()
            adapter.load_state_dict(torch.load(HERE/f"{name}.pt",map_location="cuda",weights_only=True))
        _,native,emitted=model.collect(prompts,adapter,progress=1024)
        assert torch.isfinite(native).all()
        for r,v in zip(val,emitted.tolist()):
            r[name]=(v==0)
    (HERE/"decisions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in val))
    meta.update(seconds=time.time()-start,peak=torch.cuda.max_memory_allocated())
    (HERE/"complete.json").write_text(json.dumps(meta))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    run()
