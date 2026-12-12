"""No scoring files are read here. Each prefix is retrained without accessing earlier evaluations."""
from plan79 import HERE,stage,WORLDS
from confirm import learn,deploy,prompt,brief
from regret import assign,load,Job,BANK,ALPHABET,menu,bank_menu
import random
import torch
import time
import json


@torch.no_grad()
def main():
    data=json.loads((HERE/"inputs.json").read_text())
    assert set(data)=={"bank","clinc"}
    job=Job(HERE,ALPHABET)
    job.cost.update(training={},fit_seconds=0.)
    logs=[]
    for world in WORLDS:
        bank=world=="bank"
        origin=stage(58 if bank else 69)
        previous=json.loads((origin/"inputs.json").read_text())
        assign(job,BANK if bank else ALPHABET)
        prefix=(bank_menu if bank else menu)(previous["terms"])
        texts=data["bank" if bank else "clinc"]
        assert all(type(t)==str for t in texts)
        guided=[prompt(prefix,t) for t in texts]
        shorts=[brief(t) for t in texts]
        rng=random.Random(641 if bank else 691)
        blocks=[]
        saved=[]
        costs=[]
        for t,b in enumerate(previous["train"]):
            tic=time.monotonic()
            r,y=load(t,world,b,previous["tables"][0 if world=="domain" else t],job.u.device)
            path=stage(64)/f"short{t}.pt" if bank else stage(69)/f"record{t}_short.pt"
            r["sv"]=torch.load(path,map_location=job.u.device,weights_only=True)["v"]
            blocks.append(r)
            saved.append(torch.tensor(y,device=job.u.device))
            directory,w,q,info,changes=learn(blocks,saved)
            if world=="domain":
                assert changes==0
            torch.cuda.synchronize()
            elapsed=time.monotonic()-tic
            job.cost["fit_seconds"]+=elapsed
            name=f"{world}_{t}"
            outputs,used=deploy(job,name,bank,directory,w,q,guided,shorts,rng)
            logs.extend([world,t,i,*row] for i,row in enumerate(outputs))
            costs.append(dict(n=len(directory.x),seconds=elapsed,details=info,q=q,changed=changes,
                              uses=used,archive=directory.footprint(),params=w["short"].numel()))
            del w,directory
            print("checkpoint",world,t,q,len(outputs),flush=True)
        job.cost["training"][world]=costs
    job.end(logs)


if __name__=="__main__":
    main()
