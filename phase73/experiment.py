"""Run both intervention axes on exactly the same reference prefix order."""
from restore import (Job,Probe,HERE,stage,HEADS,MODES,ALPHABET,prompt,brief,check,readout)
import torch
import json


@torch.no_grad()
def main():
    data=json.loads((stage(58)/"inputs.json").read_text())
    menu=check(data)
    job=Job(HERE,ALPHABET)
    job.cost["details"]={}
    probe=Probe(job)
    w=readout(data,job.u.device)
    long=[prompt(menu,s) for s in data["test"]]
    short=[brief(s) for s in data["test"]]
    out=[{} for s in long]
    for a in HEADS:
        for m in MODES:
            mode="record" if a=="raw" and m=="long" else m
            q=long if m in ("long","identity") else short
            name=a+"_"+m
            result=probe.run(name,mode,q,w if a=="fixed" else None)
            for r,y in zip(out,result,strict=True):
                r[name]=y
    job.end(out)


if __name__=="__main__":
    main()
