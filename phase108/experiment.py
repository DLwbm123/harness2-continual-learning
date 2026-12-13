from plan108 import *
from fit108 import read
from terminal import Readout
from calibrate import Writer
from window import match
from read101 import views
import torch
import time
import numpy as np
import json


def one(ev,seed,seq,log,rep,base,names):
    order=torch.as_tensor(seq["permutations"],device=names.device)
    votes=np.empty((G,G,B,D),dtype=np.uint8)
    routes=np.empty((G,G,B,4,D),dtype=np.uint8)
    fixed=np.empty((G,B,D),dtype=np.uint8)
    for r in range(G):
        w=Writer(names)
        support,heads,bank=[],[],[]
        for h,unit in enumerate(rotate(seq["blocks"],r)):
            w.open()
            i=(r+h)%G
            t=0
            for block in unit:
                for p,end in prefixes(block):
                    x,mat,pick=read(w,base,p,end)
                    assert len(x)==POINTS[t+1]
                    z=match(support+[x],ev.x,order)
                    value=ev.apply(mat)
                    votes[r,h,t]=value[0].cpu().numpy()
                    routes[r,h,t]=z.byte().cpu().numpy()
                    if r==0:
                        fixed[i,t]=value[1].cpu().numpy()
                    else:
                        assert np.array_equal(fixed[i,t],value[1].cpu().numpy())
                    sample=None
                    if r==0:
                        pred=torch.stack(bank+[value[0]])[z[0],ev.ix]
                        sample=ev.verify(heads+[mat[0]],z[0],pred,rep*G*B+h*B+t)
                    log.append([seed,r,h,t,pick,sample])
                    t+=1
            assert t==B and len(w.xs)==h+1
            support.append(x)
            heads.append(mat[0])
            bank.append(value[0])
    np.savez_compressed(HERE/f"series{rep}.npz",local=votes,fixed=fixed,route=routes)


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
        one(ev,s,seq,log,rep,base,names)
        print("series",rep,round(time.monotonic()-start,2),flush=True)
    (HERE/"decisions.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in log))
    cost=ev.job.cost["parts"]
    note={k:sum(a[k] for a in cost) for k in ("n","tokens","seconds")}
    note.update(elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),
                cold=ev.cold.tolist(),device=torch.cuda.get_device_name())
    (HERE/"complete.json").write_text(json.dumps(note)+"\n")
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    main()
