"""New name encodings are computed once. Branches share all training observations."""
from plan104 import *
from read101 import views,History
from calibrate import Writer
import json
import torch
import time
import numpy as np

sys.path.insert(0,str(stage(69)))
from multiview import Job,ALPHABET,brief,initial_scores


def names(terms):
    original=sys.executable
    try:
        sys.executable="python"
        job=Job(HERE,ALPHABET)
    finally:
        sys.executable=original
    raw,_=job.forward("names",[brief(s.replace("_"," ")) for s in terms])
    x,_=initial_scores(raw,job.u)
    assert x.shape==(K,2048)
    torch.save(x.cpu(),HERE/"names.pt")
    return job,x


@torch.no_grad()
def main():
    tick=time.monotonic()
    assert torch.cuda.device_count()==1 and not (HERE/"complete.json").exists()
    data=json.loads((HERE/"inputs.json").read_text())
    job,dictionary=names(data["terms"])
    base=views("cuda")
    dev=torch.load(stage(101)/"probe.pt",map_location="cuda",weights_only=True)
    logs=[]
    for rep,(seed,seq) in enumerate(zip(SEEDS,data["streams"],strict=True)):
        pred=np.empty((G,31,len(ARMS)+len(RESET),D),dtype=np.uint8)
        for roll in range(G):
            previous=History()
            method=Writer(dictionary)
            pred[roll,0]=dev["y"].byte().cpu().numpy()
            for h,block in enumerate(rotate(seq,roll)):
                coeff=method.open()
                picks=[]
                for j,b in enumerate(block):
                    request,decision=method.ask(base,b["ids"],b["priority"])
                    picks.append(decision["pick"])
                    w,reset=method.observe(base,request,b["table"],b["receipts"])
                    old,_=previous.observe(base,request[:3],b["table"],b["receipts"])
                    weights=torch.cat((w,old[:1],reset))
                    z=(dev["x"]@weights).argmax(2)
                    pred[roll,3*h+1+j]=z.byte().cpu().numpy()
                logs.append([seed,roll,h,picks,coeff])
        np.savez_compressed(HERE/f"series{rep}.npz",pred=pred)
        print("series",rep,round(time.monotonic()-tick,2),flush=True)
    (HERE/"decisions.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in logs))
    job.cost.update(seconds=time.monotonic()-tick,peak=torch.cuda.max_memory_allocated(),
                    device=torch.cuda.get_device_name())
    (HERE/"complete.json").write_text(json.dumps(job.cost)+"\n")
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    main()
