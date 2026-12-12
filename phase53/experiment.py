from pathlib import Path
from stream import history,evaluation,FORMS
from core import Run,inputs,data,ridge,assign
import torch

HERE=Path(__file__).resolve().parent

@torch.no_grad()
def main():
    run=Run(HERE)
    train=list(history(530))
    bank={}
    for name in ("single","varied"):
        use=[(r,0 if name=="single" else t) for r,t in train]
        feats=run.encode([r.describe(t,"plain") for r,t in use])
        x=inputs(feats,run.scales,"shared")
        labels=torch.tensor([r.target(t) for r,t in use],device=x.device)
        _,rhs=data(feats,labels,run.head)
        bank[name]=ridge(x,rhs)
        del x,feats,rhs
    torch.save(dict(scales=run.scales,bank=bank),HERE/"state.pt")
    bank=torch.load(HERE/"state.pt",map_location="cuda",weights_only=True)["bank"]
    rows=[]
    queries=[]
    for r in evaluation(530):
        for form in FORMS:
            for v in (0,1):
                rows.append(dict(uid=r.uid,form=form,version=v))
                queries.append(r.describe(v,form))
    assert len(queries)==6144
    for name in ("frozen",*bank):
        feats,values=run.collect(name,queries,None if name=="frozen" else run.adapter(bank[name]))
        assign(rows,name,values)
        del feats
    run.info.update(parameters=sum(w.numel() for w in bank.values()),
                    file_bytes=(HERE/"state.pt").stat().st_size)
    run.finish(rows)

if __name__=="__main__":
    main()
