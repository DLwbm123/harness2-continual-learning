from plan110 import *
from terminal import Readout
from calibrate import Writer
from read101 import views
from focus import decide
import json
import time
import torch
import numpy as np


def validate(ev):
    # Drop every future arrival in a short synthetic example.
    gen=torch.Generator(device="cuda").manual_seed(10110)
    x=torch.randn((111,16),generator=gen,device="cuda")
    xs=[x[0:8],x[8:26],x[26:64]]
    order=torch.arange(111,device=x.device)[None]
    a,b,_=decide(xs,x,order)
    p,q,_=decide(xs,x[:51],order[:,:51])
    assert torch.equal(a[:,:51],p) and torch.equal(b[:,:51],q)
    return 51


def execute(ev,s,rep,seq,base,names,log):
    order=torch.as_tensor(seq["permutations"],device=ev.x.device)
    local=np.empty((G,30,D),dtype=np.uint8)
    shared=np.empty_like(local)
    routes=np.empty((G,30,3,D),dtype=np.uint8)
    use=np.empty_like(routes,dtype=np.bool_)
    for roll in range(G):
        w=Writer(names)
        support,heads,bank=[],[],[]
        for h,blocks in enumerate(rotate(seq["blocks"],roll)):
            w.open()
            for j,b in enumerate(blocks):
                t=3*h+j
                req,action=w.ask(base,b["ids"],b["priority"])
                joint,current=w.observe(base,req,b["table"],b["receipts"])
                x=torch.cat([e[0] for e in w.current])
                winner,chosen,prior=decide(support+[x],ev.x,order)
                z=ev.apply(torch.stack([current[0],joint[0]]))
                local[roll,t]=z[0].cpu().numpy()
                shared[roll,t]=z[1].cpu().numpy()
                routes[roll,t]=winner.byte().cpu().numpy()
                use[roll,t]=chosen.cpu().numpy()
                sample=None
                if roll==0:
                    r=(t+rep)%3
                    route=torch.where(chosen[r],winner[r],h+1)
                    value=torch.stack(bank+[z[0],z[1]])[route,ev.ix]
                    sample=[r,*ev.verify(heads+[current[0],joint[0]],route,value,rep*30+t)]
                log.append([s,roll,t,action["pick"],prior,sample])
            support.append(x)
            heads.append(current[0])
            bank.append(z[0])
    np.savez_compressed(HERE/f"series{rep}.npz",local=local,shared=shared,route=routes,use=use)


@torch.no_grad()
def main():
    start=time.monotonic()
    assert torch.cuda.device_count()==1 and not (HERE/"complete.json").exists()
    data=json.loads((HERE/"inputs.json").read_text())
    ev=Readout(HERE,data["probes"])
    check=validate(ev)
    base=views("cuda")
    names=torch.load(stage(104)/"names.pt",map_location="cuda",weights_only=True)
    log=[]
    for rep,(s,seq) in enumerate(zip(SEEDS,data["schedules"],strict=True)):
        execute(ev,s,rep,seq,base,names,log)
        print("series",rep,round(time.monotonic()-start,2),flush=True)
    (HERE/"decisions.jsonl").write_text("".join(json.dumps(q,separators=(",",":"))+"\n" for q in log))
    costs=ev.job.cost["parts"]
    info={k:sum(x[k] for x in costs) for k in ("n","tokens","seconds")}
    info.update(peak=torch.cuda.max_memory_allocated(),elapsed=time.monotonic()-start,
                cold=ev.cold.tolist(),device=torch.cuda.get_device_name(),causality=check)
    (HERE/"complete.json").write_text(json.dumps(info)+"\n")
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    main()
