"""Only cached history and feedback. All choices precede their current receipts."""
from learner import Loop,Access
from setup74 import HERE,SEEDS,sequence,ARMS
import torch
import json
import time


@torch.no_grad()
def main():
    assert torch.cuda.device_count()==1
    start=time.monotonic()
    archive=Access("cuda")
    data=json.loads((HERE/"inputs.json").read_text())
    updates=[]
    with (HERE/"decisions.jsonl").open("x") as fp:
        for seed,stream in zip(SEEDS,data,strict=True):
            learner=Loop(seed,"cuda")
            audit=[]
            for t,(ids,b) in enumerate(zip(sequence(seed),stream,strict=True)):
                incoming=learner.before(t,torch.tensor(ids,device="cuda"),archive)
                fp.write("".join(json.dumps([seed,t,i,*p],separators=(",",":"))+"\n"
                                for i,p in zip(ids,incoming.tolist(),strict=True)))
                audit.append(learner.after(t,b))
            torch.cuda.synchronize()
            print("processed",seed,len(audit[-1]["changes"]),round(time.monotonic()-start,2),flush=True)
            updates.append(audit)
            del learner
    cost=dict(seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),parts=[],updates=updates)
    (HERE/"complete.json").write_text(json.dumps(cost)+"\n")


if __name__=="__main__":
    main()
