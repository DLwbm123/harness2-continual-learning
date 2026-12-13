"""Apply the selected scores in the actual model before the residual and final normalization."""
from plan107 import *
from read101 import views
from calibrate import Writer
from window import match
import json
import numpy as np
import math
import torch
import torch.nn.functional as F
import time
sys.path.insert(0,str(stage(69)))
from multiview import Job,ALPHABET,brief,initial_scores,Offset
from live102 import atomic


class Selected(Offset):
    def __init__(self,job,w,routes):
        torch.nn.Module.__init__(self)
        self.u,self.b=job.u,job.b
        self.weights=(w-w.mean(-1,keepdim=True))*math.log(9.*(K-1))
        self.routes=routes
        self.i=0

    def forward(self,ids,z,h):
        row=self.routes[self.i:self.i+len(h)]
        self.i+=len(h)
        assert len(row)==len(h)
        scores=F.normalize(h)@self.weights
        chosen=scores[row,torch.arange(len(row),device=row.device)]
        rms=(h.square().mean(1,keepdim=True)+1.e-6).sqrt()
        return (chosen*rms-h@self.u.T)@self.b


class Serving:
    def __init__(self,folder,probes):
        old=sys.executable
        try:
            sys.executable="python"
            self.job=Job(folder,ALPHABET)
        finally:
            sys.executable=old
        self.qs=[brief(q) for q in probes]
        fields,y=self.job.forward("stream",self.qs)
        self.x,_=initial_scores(fields,self.job.u)
        self.cold=torch.tensor(y,device=self.x.device)
        assert self.x.shape==(D,2048)
        self.ix=torch.arange(D,device=self.x.device)

    def advance(self,order,support,heads,joined):
        z=match(support,self.x,order)
        w=torch.stack(heads)
        predictions=(self.x@w).argmax(-1)
        main=predictions[z[0],:,self.ix].T
        extra=predictions[z[1:],0,self.ix[None]]
        ids=torch.cat([main,(self.x@joined).argmax(-1)[None],extra])
        return (w[:,0],z[0],ids[0]),z,ids

    def deploy(self,state,ids):
        if state is None:
            layer=None
            raw=self.cold[ids].tolist()
        else:
            w,route,pred=state
            layer=Selected(self.job,w,route[ids])
            raw=pred[ids].tolist()
        _,actual=self.job.forward("deployment",[self.qs[i] for i in ids],layer)
        if state is not None:
            assert layer.i==len(ids)
        return [actual,raw]


def one(ev,seq,r,base,names):
    start=time.monotonic()
    first=len(ev.job.cost["parts"])
    order=torch.as_tensor(seq["permutations"],device=names.device)
    checks=rotate(seq["check"],r)
    assert len(set(sum(checks,[])))==PER*G
    pred=np.empty((31,len(ARMS),D),dtype=np.uint8)
    which=np.full((31,4,D),255,dtype=np.uint8)
    active=np.empty((30,D),dtype=np.uint8)
    pred[0]=ev.cold.byte().cpu().numpy()
    writer=Writer(names)
    heads,support,entries=[],[],[]
    state=None
    for h,(blocks,ids) in enumerate(zip(rotate(seq["blocks"],r),checks,strict=True)):
        writer.open()
        row=dict(p=[ev.deploy(state,ids)],chosen=[])
        for j,b in enumerate(blocks):
            t=3*h+j+1
            req,dec=writer.ask(base,b["ids"],b["priority"])
            row["chosen"].append(dec["pick"])
            joined,local=writer.observe(base,req,b["table"],b["receipts"])
            current=torch.cat([a[0] for a in writer.current])
            state,z,v=ev.advance(order,support+[current],heads+[local],joined[0])
            pred[t]=v.byte().cpu().numpy()
            which[t]=z.byte().cpu().numpy()
            active[t-1]=(ev.x@local[0]).argmax(-1).byte().cpu().numpy()
            row["p"].append(ev.deploy(state,ids))
        heads.append(local)
        support.append(current)
        entries.append(row)
    for h,ids in enumerate(checks[:-1]):
        entries[h]["last"]=ev.deploy(state,ids)
    costs=ev.job.cost["parts"][first:]
    cost={k:sum(a[k] for a in costs) for k in ("n","tokens","seconds")}
    cost.update(elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    return dict(entries=entries,cost=cost),dict(pred=pred,which=which,active=active)


@torch.no_grad()
def main():
    assert torch.cuda.device_count()==1 and not (HERE/"complete.json").exists()
    data=json.loads((HERE/"inputs.json").read_text())
    ev=Serving(HERE,data["probes"])
    names=torch.load(stage(104)/"names.pt",map_location="cuda",weights_only=True)
    base=views("cuda")
    pieces,logs=[],[]
    for rep,(seed,seq) in enumerate(zip(SEEDS,data["schedules"],strict=True)):
        outputs=[]
        for roll in range(G):
            path=HERE/f"item{seed}_{roll}.json"
            archive=path.with_suffix(".npz")
            if path.exists():
                row=json.loads(path.read_text())
                with np.load(archive,allow_pickle=False) as f:
                    values=dict(f)
            else:
                row,values=one(ev,seq,roll,base,names)
                row.update(seed=seed,roll=roll)
                np.savez_compressed(archive,**values)
                atomic(path,row)
            assert (row["seed"],row["roll"])==(seed,roll)
            logs.append([seed,roll,row["entries"]])
            pieces.append(row["cost"])
            outputs.append(values)
            print("stream",seed,roll,round(row["cost"]["elapsed"],2),flush=True)
        np.savez_compressed(HERE/f"series{rep}.npz",**{k:np.stack([v[k] for v in outputs]) for k in outputs[0]})
    (HERE/"decisions.jsonl").write_text("".join(json.dumps(a,separators=(",",":"))+"\n" for a in logs))
    atomic(HERE/"complete.json",dict(parts=pieces,device=torch.cuda.get_device_name(),prefill=ev.job.cost["parts"][0]))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
