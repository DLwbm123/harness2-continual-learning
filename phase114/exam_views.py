"""Read-only multiple choice prefill. No subject names, receipts or correct answers."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/("phase112" if (ROOT/"phase112").is_dir() else "trial112")))
from design import prompt,G,N,R
DEV,HOLD=384,48
import json
import time
import os
import torch
import torch.nn.functional as F
import numpy as np
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/("phase56" if (ROOT/"phase56").is_dir() else "trial56")))
from policy import Job,base_state

def atomic(path,content):
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(content,separators=(",",":"))+"\n")
    tmp.replace(path)

@torch.no_grad()
def main():
    assert torch.cuda.device_count()==1 and not (HERE/"complete.json").exists()
    assert not (HERE/"labels.json").exists() and not (HERE/"schedule.json").exists()
    start=time.monotonic()
    data=json.loads((HERE/"inputs.json").read_text())
    repeat="repeat" in data
    q=data["q"]
    if repeat:
        assert set(data)=={"q","repeat"}
        extra=list(range(len(data["repeat"])))
        assert len(q)==2048 and len(extra)==1536
    else:
        assert set(data)=={"q","extra"}
        extra=data["extra"]
        assert len(q)==G*(R*N+DEV+HOLD) and all(len(a)==5 for a in q)
        assert len(set(extra))==len(extra)==G*R*48
    old=sys.executable
    try:
        sys.executable="python"
        job=Job(HERE,"ABCD")
    finally:
        sys.executable=old
    parts=[]
    rotations=[0,1,2,3]+([0,1,3] if repeat else [2])
    for k,rotation in enumerate(rotations):
        idx=extra if k>=4 else list(range(len(q)))
        rows=data["repeat"] if repeat and k>=4 else q
        for i in range(0,len(idx),512):
            dest=HERE/f"batch{k}_{i:05d}.npz"
            if dest.exists():
                with np.load(dest,allow_pickle=False) as p:
                    meta=json.loads(str(p["meta"]))
                    assert np.array_equal(p["ix"],idx[i:i+512]) and meta["k"]==k
                parts.append(meta)
                continue
            t=time.monotonic()
            ids=idx[i:i+512]
            qs=[prompt(rows[j],rotation,k>=4) for j in ids]
            lens=[len(job.model.tok.apply_chat_template([dict(role="user",content=p)],tokenize=True,
                        add_generation_prompt=True)) for p in qs]
            assert max(lens)<768
            feats,z,actual=job.model.collect(qs,progress=99999)
            assert z.shape==(len(ids),4) and torch.isfinite(z).all()
            diff=z.amax(1)-z.gather(1,actual[:,None]).flatten()
            s=torch.roll(z.float(),rotation,dims=-1).cpu().numpy()
            native=(actual.cpu().numpy()+rotation)%4
            content=dict(ix=np.array(ids),score=s,decision=native)
            if k==0:
                content.update(x=F.normalize(base_state(feats)).cpu().numpy())
            meta=dict(k=k,start=i,n=len(ids),tokens=sum(lens),max_length=max(lens),
                      seconds=time.monotonic()-t,agree=int((z.argmax(1)==actual).sum()),
                      topgap=float(diff.max()),peak=torch.cuda.max_memory_allocated())
            parts.append(meta)
            with dest.with_suffix(".pending").open("wb") as f:
                np.savez(f,meta=json.dumps(meta),**content)
            dest.with_suffix(".pending").replace(dest)
            print("read",k,i,len(ids),sum(lens),round(meta["seconds"],2),flush=True)
            del feats
    assert sum(p["n"] for p in parts)==4*len(q)+(len(rotations)-4)*len(extra)
    atomic(HERE/"complete.json",dict(parts=parts,seconds=time.monotonic()-start,
            peak=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name()))
    if torch.distributed.is_initialized():torch.distributed.destroy_process_group()

if __name__=="__main__":main()
