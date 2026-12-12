from normalize import view,combine,HERE,LETTERS
from policy import Job,Change,correction,fit,features
from collections import Counter
import json
import torch


@torch.no_grad()
def main():
    job=Job(HERE)
    data=json.loads((HERE/"inputs.json").read_text())
    hist,test=data[:1536],data[1536:]
    assert len(test)==3072 and {r["id"] for r in hist}.isdisjoint(r["id"] for r in test)
    assert all(set(r)=={"id","site","d","notice","obs"} for r in hist)
    assert all(set(r)=={"id","site","d","notice"} for r in test)
    rows=[dict(id=r["id"],v=i%2) for i,r in enumerate(test)]
    weights={}
    for canonical,names in ((False,("frozen","uniform","pool")),(True,("flipped","sign","both"))):
        q,_,m=zip(*(view(r,canonical) for r in hist))
        feats,_=job.forward("learn"+str(int(canonical)),q)
        x,z=features(feats,job.u)
        for name,ms in zip(names[1:],(m,combine(q,m)),strict=True):
            mask=torch.tensor(ms,device=x.device)
            job.cost[name]=dict(unique=len(set(q)),candidates=dict(Counter(mask.sum(1).tolist())))
            weights[name]=fit(x,correction(z,mask,"uniform"))
        del feats,x,z
    torch.save(weights,HERE/"state.pt")
    weights=torch.load(HERE/"state.pt",map_location="cuda",weights_only=True)
    job.cost["bytes"]=(HERE/"state.pt").stat().st_size
    for canonical,names in ((False,("frozen","uniform","pool")),(True,("flipped","sign","both"))):
        qs,flips,_=zip(*(view(r,canonical) for r in test))
        for name in names:
            feats,choices=job.forward(name,qs,Change(weights[name],job.b) if name in weights else None)
            for r,flip,k in zip(rows,flips,choices,strict=True):
                r[name]=LETTERS[k^4 if flip else k]
            del feats
    job.end(rows)


if __name__=="__main__":
    main()
