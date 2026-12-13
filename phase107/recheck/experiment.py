"""Inspect only the two affected rotations. Do not change any predictions."""
from pathlib import Path
import sys
import time
import json
import torch
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/("phase107" if (ROOT/"phase107").exists() else "trial107")))
from plan107 import stage,rotate,D,G,K
from read101 import views
from calibrate import Writer
from window import match


@torch.no_grad()
def main():
    start=time.monotonic()
    assert torch.cuda.device_count()==1
    p=stage(107)
    rep=8
    seq=json.loads((p/"inputs.json").read_text())["schedules"][rep]
    info=np.load(p/f"series{rep}.npz",allow_pickle=False)
    original,route,independent=(info[k] for k in ("pred","which","active"))
    names=torch.load(stage(104)/"names.pt",map_location="cuda",weights_only=True)
    x=torch.load(stage(101)/"probe.pt",map_location="cuda",weights_only=True)["x"]
    packet=views("cuda")
    order=torch.as_tensor(seq["permutations"],device=x.device)
    rows=[]
    total=0
    ix=torch.arange(D,device=x.device)
    for r in (1,7):
        writer=Writer(names)
        support,heads=[],[]
        for h,blocks in enumerate(rotate(seq["blocks"],r)):
            writer.open()
            for j,b in enumerate(blocks):
                t=h*3+j+1
                req,_=writer.ask(packet,b["ids"],b["priority"])
                _,local=writer.observe(packet,req,b["table"],b["receipts"])
                current=torch.cat([q[0] for q in writer.current])
                z=match(support+[current],x,order)
                assert np.array_equal(z.cpu().numpy(),route[r,t])
                tensor=torch.stack(heads+[local])
                scores=x@tensor
                result=scores.argmax(-1)[z,0,ix[None]]
                source=original[r,t,[0,4,5,6]]
                assert np.array_equal(result.cpu().numpy(),source)
                raw=x@local[0]
                assert np.array_equal(raw.argmax(-1).cpu().numpy(),independent[r,t-1])
                prior=np.minimum(3*(1+route[r,t].astype(int)),t)-1
                alone=independent[r,prior,np.arange(D)]
                total+=alone.size
                for a,i in zip(*np.nonzero(source!=alone),strict=True):
                    q=int(z[a,i])
                    one=x@tensor[q,0]
                    first=int(one[i].argmax())
                    second=int(scores[q,0,i].argmax())
                    assert first==int(alone[a,i]) and second==int(source[a,i]) and first!=second
                    cols=[first,second]
                    fp64=x[i].double()@tensor[q,0].double()
                    rows.append([rep,r,t,int(a),int(i),q,first,second,one[i,cols].tolist(),
                                 scores[q,0,i,cols].tolist(),fp64[cols].tolist()])
            support.append(current)
            heads.append(local)
    out=dict(rows=rows,checked=total,seconds=time.monotonic()-start,
             peak=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name())
    (HERE/"complete.json").write_text(json.dumps(out,separators=(",",":"))+"\n")
    print("reproduced",total,"locations",len(rows))


if __name__=="__main__":
    main()
