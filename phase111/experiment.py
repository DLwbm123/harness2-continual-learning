"""Keep the dense protocol unchanged and store continuous retrieval and local decisions."""
from plan111 import *
from fit108 import read
from terminal import Readout
from calibrate import Writer
from window import match
from read101 import views
from live102 import atomic
import torch
import time
import numpy as np
import json


def one(ev,s,seq,rep,base,names):
    order=torch.as_tensor([seq["order"]],device=names.device)
    local=np.empty((G,G,B,D),dtype=np.uint8)
    route=np.empty_like(local)
    offset=len(ev.job.cost["parts"])
    start=time.monotonic()
    log=[]
    for r in range(G):
        w=Writer(names)
        support,heads,bank=[],[],[]
        for h,unit in enumerate(rotate(seq["blocks"],r)):
            w.open()
            t=0
            picks=[]
            for block in unit:
                for p,end in prefixes(block):
                    x,mat,pick=read(w,base,p,end)
                    assert len(x)==POINTS[t+1]
                    z=match(support+[x],ev.x,order)[0]
                    value=ev.apply(mat)[0]
                    local[r,h,t]=value.cpu().numpy()
                    route[r,h,t]=z.byte().cpu().numpy()
                    sample=None
                    if r==0 and inspect_at(rep,h,t):
                        served=torch.stack(bank+[value])[z,ev.ix]
                        sample=ev.verify(heads+[mat[0]],z,served,rep*G+h)
                    if end:
                        picks.append(pick)
                    if sample is not None:
                        log.append([s,r,h,t,sample])
                    t+=1
            log.append([s,r,h,-1,picks])
            assert t==B
            support.append(x)
            heads.append(mat[0])
            bank.append(value)
    archive=HERE/f"series{rep}.npz"
    with archive.with_suffix(".pending").open("wb") as f:
        np.savez_compressed(f,local=local,route=route)
    archive.with_suffix(".pending").replace(archive)
    checks=ev.job.cost["parts"][offset:]
    record={k:sum(x[k] for x in checks) for k in ("n","tokens","seconds")}
    record.update(elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    assert record["n"]==G*16
    return dict(log=log,part=record,seed=s)


@torch.no_grad()
def main():
    assert torch.cuda.device_count()==1 and not (HERE/"complete.json").exists()
    data=json.loads((HERE/"inputs.json").read_text())
    ev=Readout(HERE,data["probes"])
    base=views("cuda")
    names=torch.load(stage(104)/"names.pt",map_location="cuda",weights_only=True)
    log,parts=[],[]
    for rep,(s,seq) in enumerate(zip(SEEDS,data["schedules"],strict=True)):
        path=HERE/f"item{rep}.json"
        if path.exists():
            saved=json.loads(path.read_text())
            assert (HERE/f"series{rep}.npz").exists()
        else:
            saved=one(ev,s,seq,rep,base,names)
            atomic(path,saved)
        assert saved["seed"]==s
        log.extend(saved["log"])
        parts.append(saved["part"])
        print("series",rep,round(parts[-1]["elapsed"],2),flush=True)
    (HERE/"decisions.jsonl").write_text("".join(json.dumps(a,separators=(",",":"))+"\n" for a in log))
    atomic(HERE/"complete.json",dict(parts=parts,prefill=ev.job.cost["parts"][0],
            device=torch.cuda.get_device_name(),cold=ev.cold.tolist()))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    main()
