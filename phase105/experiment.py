from plan105 import *
from read101 import views,History
from relation import Protected
from calibrate import Writer
import json
import numpy as np
import time
import torch


@torch.no_grad()
def main():
    start=time.monotonic()
    assert torch.cuda.device_count()==1 and not (HERE/"complete.json").exists()
    data=json.loads((HERE/"inputs.json").read_text())
    base=views("cuda")
    dev=torch.load(stage(101)/"probe.pt",map_location="cuda",weights_only=True)
    dictionary=torch.load(stage(104)/"names.pt",map_location="cuda",weights_only=True)
    logs=[]
    for rep,(seed,group) in enumerate(zip(SEEDS,data["pools"],strict=True)):
        pred=np.empty((G,len(LEVELS),4,len(ARMS),D),dtype=np.uint8)
        for t in range(G):
            for level,h in enumerate(LEVELS):
                a=History()
                b=Protected("cuda")
                c=Writer(dictionary)
                queried=[]
                seen=set()
                for k,block in enumerate(itinerary(group,t,h)):
                    b.open()
                    theta=c.open()
                    for j,f in enumerate(block):
                        assert not seen.intersection(f["ids"])
                        seen.update(f["ids"])
                        proposal,info=c.ask(base,f["ids"],f["priority"])
                        queried.append(info["pick"])
                        args=(base,proposal[:3],f["table"],f["receipts"])
                        v1,_=a.observe(*args)
                        v2,_=b.update(*args,j==2)
                        v3,reset=c.observe(base,proposal,*args[2:])
                        if k==8 and j==2 or k==9:
                            weights=torch.cat((v1[:1],v2[:4],v3[:3],reset))
                            values=(dev["x"] @ weights).argmax(-1)
                            if k==8:
                                values[-3:]=dev["y"]
                            pred[t,level,0 if k==8 else j+1]=values.byte().cpu().numpy()
                assert len(seen)==1280 and sum(map(len,queried))==240
                logs.append([seed,t,h,queried,theta])
        assert np.array_equal(pred[:,0,:,-2],pred[:,1,:,-2])
        assert np.array_equal(pred[:,0,:,-2],pred[:,2,:,-2])
        np.savez_compressed(HERE/f"series{rep}.npz",pred=pred)
        print("series",rep,round(time.monotonic()-start,2),flush=True)
    (HERE/"decisions.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in logs))
    cost=dict(seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name())
    (HERE/"complete.json").write_text(json.dumps(cost)+"\n")


if __name__=="__main__":
    main()
