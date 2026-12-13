from plan103 import HERE,SEEDS,CUTS,ARMS,D,G,stage,rotate
from read101 import History,views
from relation import Protected
import torch
import time
import numpy as np
import json


@torch.no_grad()
def main():
    tick=time.monotonic()
    assert torch.cuda.device_count()==1 and not (HERE/"complete.json").exists()
    data=json.loads((stage(101)/"inputs.json").read_text())
    history=iter(json.loads(row) for row in (stage(101)/"decisions.jsonl").read_text().splitlines())
    cache=torch.load(stage(101)/"probe.pt",map_location="cuda",weights_only=True)
    packet=views("cuda")
    logs=[]
    for rep,(seed,seq) in enumerate(zip(SEEDS,data["streams"],strict=True)):
        result=np.empty((G,31,len(ARMS),D),dtype=np.uint8)
        for roll in range(G):
            prior=History()
            policy=Protected("cuda")
            result[roll,0]=cache["y"].byte().cpu().numpy()
            for h,block in enumerate(rotate(seq,roll)):
                policy.open()
                for j,b in enumerate(block):
                    t=3*h+j
                    request,note=prior.ask(packet,b["ids"],b["priority"])
                    s,a,u,fixed,_=next(history)
                    assert [s,a,u]==[seed,roll,t] and fixed["pick"]==note["pick"]
                    prev,_=prior.observe(packet,request,b["table"],b["receipts"])
                    w,stats=policy.update(packet,request,b["table"],b["receipts"],j==2)
                    w=torch.cat((w,prev[:2]))
                    pred=(cache["x"]@w).argmax(2)
                    result[roll,t+1]=pred.byte().cpu().numpy()
                    logs.append([s,a,t,note["pick"],stats])
        np.savez_compressed(HERE/f"series{rep}.npz",pred=result)
        print("series",rep,round(time.monotonic()-tick,2),flush=True)
    assert next(history,None) is None
    (HERE/"decisions.jsonl").write_text("".join(json.dumps(a,separators=(",",":"))+"\n" for a in logs))
    cost=dict(seconds=time.monotonic()-tick,peak=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name())
    (HERE/"complete.json").write_text(json.dumps(cost)+"\n")


if __name__=="__main__":
    main()
