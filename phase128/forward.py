"""Collect both fixed views plus a training-only interpretation of later questions."""
from views import read, stage, HERE
import time
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(stage(56)))
from policy import Job,base_state


def save(path,**data):
    tmp=path.with_suffix(".pending")
    with tmp.open("wb") as fd:
        np.savez(fd,**data)
    tmp.replace(path)


@torch.no_grad()
def main():
    assert torch.cuda.device_count()==1 and not (HERE/"complete.json").exists()
    assert not any((HERE/n).exists() for n in ("labels.json","local_ids.json","reference.json"))
    start=time.monotonic()
    prompts,keys=read()
    save(HERE/"index.npz",rows=np.asarray(keys,dtype=np.int32))
    print("rows",list(map(len,prompts)),flush=True)
    original=sys.executable
    try:
        sys.executable="python"
        job=Job(HERE,"YN")
    finally:
        sys.executable=original
    parts=[]
    for k,questions in enumerate(prompts):
        for i in range(0,len(questions),512):
            path=HERE/f"part{k}_{i:05d}.npz"
            batch=questions[i:i+512]
            if path.exists():
                with np.load(path,allow_pickle=False) as cache:
                    row=json.loads(str(cache["meta"]))
                    assert (row["k"],row["i"],row["n"])==(k,i,len(batch))
                parts.append(row)
                continue
            tick=time.monotonic()
            sizes=[len(job.model.tok.apply_chat_template([dict(role="user",content=p)],
                     tokenize=True,add_generation_prompt=True)) for p in batch]
            assert max(sizes)<768
            feats,z,y=job.model.collect(batch,progress=99999)
            assert z.shape==(len(batch),2) and torch.isfinite(z).all()
            data=dict(margin=(z[:,0]-z[:,1]).float().cpu().numpy(),
                      yes=(y==0).cpu().numpy())
            if k==0:
                x=F.normalize(base_state(feats))
                assert x.shape==(len(batch),2048) and torch.isfinite(x).all()
                data["x"]=x.cpu().numpy()
            row=dict(k=k,i=i,n=len(batch),tokens=sum(sizes),max_tokens=max(sizes),
                     seconds=time.monotonic()-tick,matching=int((z.argmax(1)==y).sum()))
            save(path,meta=json.dumps(row),**data)
            parts.append(row)
            print("view",k,i+len(batch),"/",len(questions),round(row["seconds"],1),flush=True)
            del feats
    counts=[sum(p["n"] for p in parts if p["k"]==k) for k in range(len(prompts))]
    assert counts==list(map(len,prompts))
    info=dict(parts=parts,seconds=time.monotonic()-start,counts=counts,
              peak=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name())
    (HERE/"complete.json").write_text(json.dumps(info,indent=2)+"\n")
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    main()
