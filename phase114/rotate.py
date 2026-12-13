"""Control for a physical letter preference, retaining every original training feature."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
import time
import importlib.util
from itertools import permutations
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
previous=ROOT/"trial115"
sys.path.insert(0,str(previous))
from observations import Readouts,exams,tensor
spec=importlib.util.spec_from_file_location("learner",previous/"experiment.py")
learner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(learner)
learner.HERE=HERE


def new_views():
    src=ROOT/"trial118"
    obs=json.loads((src/"complete.json").read_text())
    x=np.full((2048,2048),np.nan,dtype=np.float32)
    z=np.full((2048,4,4),np.nan)
    a=np.full(2048,-1,dtype=int)
    checks=np.full((1536,4),-1,dtype=int)
    for m in obs["parts"]:
        k,i=m["k"],m["start"]
        with np.load(src/f"batch{k}_{i:05d}.npz",allow_pickle=False) as f:
            assert m==json.loads(str(f["meta"]))
            ix=f["ix"]
            if k>=4:
                checks[ix,(0,1,3)[k-4]]=f["decision"]
            else:
                z[ix,k]=f["score"]
                if k==0:
                    x[ix]=f["x"]
                    a[ix]=f["decision"]
    assert np.isfinite(x).all() and np.isfinite(z).all() and a.min()>=0
    return x,z,a,checks


def balanced(t,pred):
    return (t.balanced==pred[:,None]).mean(1)


@torch.no_grad()
def main():
    start=time.monotonic()
    assert torch.cuda.device_count()==1 and not (HERE/"complete.json").exists()
    device="cuda"
    original=exams(ROOT/"trial116",device)
    x,z,a,checks=new_views()
    for r,tasks in enumerate(original):
        for j,t in enumerate(tasks):
            # Original extra probes were requested in service-major then bundle-major order.
            offset=(8*j+r)*48
            checks[offset:offset+48,2]=t.blind
            t.balanced=checks[offset:offset+48]
            ids=slice(512*j,512*(j+1))
            t.x[2]=tensor(x[ids],device)
            t.z[2]=z[ids]
            t.actual[2]=a[ids]
    assert (checks>=0).all()
    phys=(checks-np.arange(4)[None,:])%4
    profile=dict(physical=[np.bincount(col,minlength=4).tolist() for col in phys.T],
                 same_letter=int((phys==phys[:,0,None]).all(1).sum()),
                 same_content=int((checks==checks[:,0,None]).all(1).sum()),n=len(phys))
    print("probe summary",profile,flush=True)
    notes=[]
    for r,tasks in enumerate(original):
        bank=Readouts(tasks,device)
        for mode in ("single","balanced"):
            if mode=="balanced":
                for t in tasks:t.feedback=balanced.__get__(t)
            for n in (3,4):
                name=mode+str(n)
                notes.append(learner.run(tasks,list(permutations(range(n))),name,r,device,bank))
        bank.release()
    report=dict(arms=learner.ARMS,parts=notes,profile=profile,seconds=time.monotonic()-start,
                peak=torch.cuda.max_memory_allocated())
    (HERE/"complete.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
