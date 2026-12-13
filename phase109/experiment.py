"""Sealed local heads. Save rejection decisions to cross teacher and retrieval offline."""
from plan109 import *
from fit108 import read
from terminal import Readout
from calibrate import Writer
from window import match
from read101 import views
import torch
import numpy as np
import time
import json


def new(w):
    # The joint ridge head has no role in local writes, acquisitions or G,b.
    w.xs=[]
    w.saved=[]
    w.live=None
    return w.open()


def fit_history(w,base,units):
    support,weights=[],[]
    assert len(units)==9
    for blocks in units:
        new(w)
        for b in blocks:
            req,act=w.ask(base,b["ids"],b["priority"])
            assert act["pick"]==list(range(4,len(b["ids"]),5))
            _,mat=w.observe(base,req,b["table"],b["receipts"])
        support.append(w.xs[0])
        weights.append(mat[0])
    return support,weights


def evaluate(ev,base,names,units,order,sample_id):
    w=Writer(names)
    support,weights=fit_history(w,base,units[:-1])
    theta=new(w)
    older=torch.stack([ev.apply(v) for v in weights])
    first=match(support,ev.x,order)[0]
    rejected=[older[first,ev.ix]]
    choices,checks=[],[]
    for b in units[-1]:
        for p,end in prefixes(b):
            x,mat,_=read(w,base,p,end)
            z=match(support+[x],ev.x,order)[0]
            current=ev.apply(mat[0])
            choices.append(current)
            bundle=torch.cat((older,current[None]),0)
            selected=bundle[z,ev.ix]
            rejected.append(selected.masked_fill(z==9,255))
            if len(x) in (32,128):
                checks.append(ev.verify(weights+[mat[0]],z,selected,sample_id+len(checks)))
    return torch.stack(choices),torch.stack(rejected),theta[0],checks


@torch.no_grad()
def main():
    start=time.monotonic()
    assert torch.cuda.device_count()==1 and not (HERE/"complete.json").exists()
    data=json.loads((HERE/"inputs.json").read_text())
    ev=Readout(HERE,data["probes"])
    base=views("cuda")
    names=torch.load(stage(104)/"names.pt",map_location="cuda",weights_only=True)
    log=[]
    for rep,(s,seq) in enumerate(zip(SEEDS,data["schedules"],strict=True)):
        order=torch.as_tensor([seq["order"]],device=ev.x.device)
        local=np.empty((G,3,B,D),dtype=np.uint8)
        old=np.empty((G,3,B+1,D),dtype=np.uint8)
        for t in range(G):
            for j,value in enumerate(LEVELS):
                units=itinerary(seq["library"],t,value)
                assert len({q for unit in units for b in unit for q in b["ids"]})==1280
                before,serving,param,checks=evaluate(ev,base,names,units,order,2*len(log))
                local[t,j]=before.cpu().numpy()
                old[t,j]=serving.cpu().numpy()
                log.append([s,t,value,param,checks])
        np.savez_compressed(HERE/f"series{rep}.npz",local=local,old=old)
        print("series",rep,round(time.monotonic()-start,2),flush=True)
    (HERE/"decisions.jsonl").write_text("".join(json.dumps(a,separators=(",",":"))+"\n" for a in log))
    cost=ev.job.cost["parts"]
    note={k:sum(a[k] for a in cost) for k in ("n","tokens","seconds")}
    note.update(elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),
                cold=ev.cold.tolist(),device=torch.cuda.get_device_name())
    (HERE/"complete.json").write_text(json.dumps(note)+"\n")
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    main()
