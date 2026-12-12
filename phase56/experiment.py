from policy import Job,Change,HERE,torch,json,features,correction,fit,Counter
from rules import allowed,prompt,ARMS,LETTERS


@torch.no_grad()
def main():
    job=Job()
    data=json.loads((HERE/"inputs.json").read_text())
    train=data[:1536]
    test=data[1536:]
    assert len(test)==3072
    assert all(set(r)=={"id","site","d","notice","obs"} for r in train)
    assert all(set(r)=={"id","site","d","notice"} for r in test)
    assert not {r["id"] for r in test}&{r["id"] for r in train}
    mask=torch.tensor([allowed(x) for x in train],device=job.b.device)
    job.cost["sizes"]=dict(Counter(mask.sum(1).tolist()))
    bank={}
    for abstract,names in ((False,("raw_set",)),(True,("hard","uniform","set"))):
        feats,_=job.forward("train"+str(int(abstract)),[prompt(x,abstract) for x in train])
        x,z=features(feats,job.u)
        for a in names:
            c=correction(z,mask,a.split("_")[-1])
            bank[a]=fit(x,c)
        del feats,x,z
    torch.save(bank,HERE/"state.pt")
    bank=torch.load(HERE/"state.pt",map_location="cuda",weights_only=True)
    job.cost["bytes"]=(HERE/"state.pt").stat().st_size
    rows=[dict(id=r["id"],v=j%2) for j,r in enumerate(test)]
    for a in ARMS:
        block,y=job.forward(a,[prompt(r,not a.startswith("raw_")) for r in test],
                            Change(bank[a],job.b) if a in bank else None)
        for r,i in zip(rows,y,strict=True):
            r[a]=LETTERS[i]
        del block
    job.end(rows)


if __name__=="__main__":
    main()
