"""Deploy a frozen short-prompt head. Probe predictions are never passed back."""
from plan102 import stage, D,G,K,PER,rotate
from read101 import views
import json
import math
import sys
import time
import torch
import numpy as np
sys.path.insert(0,str(stage(69)))
from multiview import Job,ALPHABET,Direct,brief


def atomic(where, content):
    temp=where.with_suffix(".pending")
    temp.write_text(json.dumps(content,separators=(",",":"))+"\n")
    temp.replace(where)


class Evaluator:
    def __init__(self,folder,questions):
        # Subprocesses such as the registry lookup inherit the selected environment.
        old=sys.executable
        try:
            sys.executable="python"
            self.job=Job(folder,ALPHABET)
        finally:
            sys.executable=old
        self.queries=[brief(q) for q in questions]
        self.cache=torch.load(stage(101)/"probe.pt",map_location="cuda",weights_only=True)
        assert self.cache["x"].shape==(D,2048)

    def predict(self,w,ids):
        layer=None
        if w is None:
            raw=self.cache["y"][ids].tolist()
        else:
            raw=(self.cache["x"][ids]@w).argmax(1).tolist()
            layer=Direct(self.job,(w-w.mean(1,keepdim=True))*math.log(9.*(K-1)))
        _,actual=self.job.forward("probe",[self.queries[i] for i in ids],layer)
        return [actual,raw]


@torch.no_grad()
def run(folder,seeds,learner,load_extra=None):
    assert torch.cuda.device_count()==1 and not (folder/"complete.json").exists()
    data=json.loads((folder/"inputs.json").read_text())
    assert set(data)=={"schedules","probes"}
    ev=Evaluator(folder,data["probes"])
    base=views("cuda")
    extra=load_extra() if load_extra else None
    logs=[]
    pieces=[]
    for seed,group in zip(seeds,data["schedules"],strict=True):
        for roll in range(G):
            path=folder/f"item{seed}_{roll}.json"
            if path.exists():
                saved=json.loads(path.read_text())
            else:
                train=rotate(group["train"],roll)
                checks=rotate(group["check"],roll)
                assert len(set(sum(checks,[])))==PER*G
                begin=time.monotonic()
                offset=len(ev.job.cost["parts"])
                w=None
                model=learner(extra) if extra is not None else learner()
                entries=[]
                for h,(block,ids) in enumerate(zip(train,checks,strict=True)):
                    row=dict(p=[ev.predict(w,ids)],chosen=[])
                    for j,b in enumerate(block):
                        proposal,decision=model.ask(base,b["ids"],b["priority"])
                        row["chosen"].append(decision["pick"])
                        weights,_=model.observe(base,proposal,b["table"],b["receipts"])
                        w=weights[0]
                        row["p"].append(ev.predict(w,ids))
                    entries.append(row)
                last=np.asarray(ev.predict(w,sum(checks[:-1],[]))).reshape(2,G-1,PER)
                for h in range(G-1):
                    entries[h]["last"]=last[:,h].tolist()
                parts=ev.job.cost["parts"][offset:]
                note={k:sum(q[k] for q in parts) for k in ("tokens","n","seconds")}
                note.update(elapsed=time.monotonic()-begin,peak=torch.cuda.max_memory_allocated())
                saved=dict(seed=seed,roll=roll,entries=entries,cost=note)
                atomic(path,saved)
            assert saved["seed"]==seed and saved["roll"]==roll
            logs.append([seed,roll,saved["entries"]])
            pieces.append(saved["cost"])
            print("stream",seed,roll,round(saved["cost"]["elapsed"],2),flush=True)
    (folder/"decisions.jsonl").write_text("".join(json.dumps(a,separators=(",",":"))+"\n" for a in logs))
    atomic(folder/"complete.json",dict(parts=pieces,device=torch.cuda.get_device_name()))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
