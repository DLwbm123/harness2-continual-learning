from plan106 import *
from read101 import views
from calibrate import Writer
from route import decide,filter_prefix,sequential
import torch
import time
import json
import numpy as np


def check():
    gen=torch.Generator(device="cuda").manual_seed(1006)
    data=torch.randn((2,211,10),generator=gen,device="cuda",dtype=torch.double)*2.
    test=filter_prefix(data)
    err=float((test-torch.stack([sequential(v) for v in data])).abs().max())
    assert err<1.e-10 and torch.allclose(filter_prefix(data[:,:83]),test[:,:83],atol=1.e-12)
    return err


@torch.no_grad()
def main():
    tick=time.monotonic()
    assert torch.cuda.device_count()==1 and not (HERE/"complete.json").exists()
    test=check()
    data=json.loads((HERE/"inputs.json").read_text())
    base=views("cuda")
    dev=torch.load(stage(101)/"probe.pt",map_location="cuda",weights_only=True)
    names=torch.load(stage(104)/"names.pt",map_location="cuda",weights_only=True)
    notes=[]
    ix=torch.arange(D,device=names.device)
    x=dev["x"]
    for rep,(seed,schedule) in enumerate(zip(SEEDS,data,strict=True)):
        shape=(G,31)
        pred=np.empty((*shape,len(ARMS),D),dtype=np.uint8)
        which=np.full((*shape,len(ROUTES),D),255,dtype=np.uint8)
        order=torch.as_tensor(schedule["permutations"],device=x.device)
        active=np.empty((G,30,D),dtype=np.uint8)
        for roll in range(G):
            w=Writer(names)
            pred[roll,0]=dev["y"].byte().cpu().numpy()
            bank=[]
            support=[]
            for h,blocks in enumerate(rotate(schedule["blocks"],roll)):
                w.open()
                for j,b in enumerate(blocks):
                    t=h*3+j+1
                    req,action=w.ask(base,b["ids"],b["priority"])
                    joined,local=w.observe(base,req,b["table"],b["receipts"])
                    history=torch.cat([part[0] for part in w.current])
                    routing,temp=decide(support+[history],x,order)
                    votes=(x@local).argmax(-1)
                    active[roll,t-1]=votes[0].byte().cpu().numpy()
                    candidates=torch.stack(bank+[votes])
                    chosen=candidates[routing[0],:,ix].T
                    extra=candidates[routing[1:],0,ix[None]]
                    served=torch.cat((chosen,(x@joined[0]).argmax(-1)[None],extra))
                    assert served.shape==(len(ARMS),D)
                    pred[roll,t]=served.byte().cpu().numpy()
                    which[roll,t]=routing.byte().cpu().numpy()
                    notes.append([seed,roll,t,action["pick"],temp])
                    if j==2:
                        support.append(history)
                        bank.append(votes)
        np.savez_compressed(HERE/f"series{rep}.npz",pred=pred,which=which,active=active)
        print("series",rep,round(time.monotonic()-tick,2),flush=True)
    (HERE/"decisions.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in notes))
    cost=dict(seconds=time.monotonic()-tick,peak=torch.cuda.max_memory_allocated(),
              prefix_error=test,device=torch.cuda.get_device_name())
    (HERE/"complete.json").write_text(json.dumps(cost)+"\n")


if __name__=="__main__":
    main()
