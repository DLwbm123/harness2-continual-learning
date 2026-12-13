"""GPU runner. The only probe inputs are texts. Neither probe scoring nor answers live here."""
from plan101 import HERE, SEEDS, CUTS, ARMS, D, G, K, stage, rotate, native_subset
from read101 import views, History
import sys
import json
import math
import time
import numpy as np
import torch

sys.path.insert(0,str(stage(69)))
from multiview import Job, ALPHABET, brief, Direct, initial_scores


def save(path, **tensors):
    temp = path.with_suffix(".pending")
    with temp.open("wb") as f:
        np.savez_compressed(f, **tensors)
    temp.replace(path)


def collect(job, texts):
    queries = [brief(q) for q in texts]
    features,y = job.forward("evaluation",queries)
    x,_ = initial_scores(features,job.u)
    assert x.shape==(D,2048)
    actual = torch.tensor(y,device=x.device)
    torch.save(dict(x=x.cpu(),y=actual.cpu()), HERE/"probe.pt")
    return queries,x,actual


def check(job, t, qs, w, matrix):
    ids = native_subset(t)
    scale = math.log(9.*(K-1))
    layer = Direct(job,(w-w.mean(1,keepdim=True))*scale)
    _,reference = job.forward(f"reference{t}",[qs[i] for i in ids],layer)
    return [reference,matrix[ids].tolist(),layer.pred]


@torch.no_grad()
def main():
    start = time.monotonic()
    assert torch.cuda.device_count()==1 and not (HERE/"complete.json").exists()
    data = json.loads((HERE/"inputs.json").read_text())
    assert set(data)=={"streams","probes"}
    job = Job(HERE,ALPHABET)
    qs,x,cold = collect(job,data["probes"])
    packet = views(x.device)
    probes = []
    log = []
    for seq,(seed,sequence) in enumerate(zip(SEEDS,data["streams"],strict=True)):
        pred = np.empty((G,1+3*G,len(ARMS),D),dtype=np.uint8)
        for roll in range(G):
            model = History()
            pred[roll,0] = cold.cpu().numpy()
            seen = set()
            for h,block in enumerate(rotate(sequence,roll)):
                assert len(block)==3
                for j,b in enumerate(block):
                    t = h*3+j
                    assert set(b)=={"ids","priority","table","receipts"}
                    assert not seen.intersection(b["ids"])
                    seen.update(b["ids"])
                    proposal,row = model.ask(packet,b["ids"],b["priority"])
                    weights,note = model.observe(packet,proposal,b["table"],b["receipts"])
                    assert note["n"]==128*h+CUTS[j+1]
                    log.append([seed,roll,t,row,note])
                    p = (x @ weights).argmax(2)
                    pred[roll,t+1] = p.byte().cpu().numpy()
                    if not seq and not roll:
                        probes.append(check(job,t,qs,weights[0],p[0]))
            assert len(seen)==G*128
            if not roll or roll==9:
                print("progress",seed,roll,round(time.monotonic()-start,2),flush=True)
        save(HERE/f"series{seq}.npz",pred=pred)
    (HERE/"decisions.jsonl").write_text("".join(json.dumps(a,separators=(",",":"))+"\n" for a in log))
    job.cost.update(checks=probes,seconds=time.monotonic()-start,
                    peak=torch.cuda.max_memory_allocated(),fits=len(log),device=torch.cuda.get_device_name())
    (HERE/"complete.json").write_text(json.dumps(job.cost)+"\n")


if __name__=="__main__":
    main()
