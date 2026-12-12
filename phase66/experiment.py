"""Read all prior outputs before exposing the current block's queue receipts."""
from writer import (ALPHABET,HERE,stage,Writer,Job,ARMS,prompt,check,initial_scores,Direct,Bank,
                    cached_block,support,reconstruct,code,fit)
import json
import torch


@torch.no_grad()
def main():
    data=json.loads((stage(58)/"inputs.json").read_text())
    prefix=check(data)
    job=Job(HERE,ALPHABET)
    book=Writer(job,data["terms"])
    bank=Bank()
    rows=[]
    for t,block in enumerate(data["train"]):
        texts=[r["text"] for r in block]
        state=cached_block(stage(60),t,job.u.device)
        x,v=state["x"],state["v"]
        assert len(x)==len(texts)
        if t:
            score=x@w
            pred=book.choose(t,texts,score.argmax(1).tolist(),score,bank,targets)
        else:
            pred=[dict(**{a:i for a in ARMS},gap=-1.,alt=-1,version=-1,enabled=False)
                  for i in state["y"].tolist()]
            book.events.append(dict(created=[],attempted=[],modified=[]))
        rows.extend(dict(step=t,**r) for r in pred)
        mask=support([r["receipt"] for r in block],data["tables"][t],x.device)
        book.feedback(t,texts,pred,mask)
        bank.add(x,mask,v)
        targets=reconstruct(bank,t)[0]
        w=fit(bank.x,code(targets))
        print("cards",t,len(book.book),sum(c["version"] for c in book.book.values()),flush=True)
    # This archive is private. Only numeric events go to the public scorer.
    with (HERE/"private.json").open("x") as f:
        json.dump([dict(ids=p,**c) for p,c in book.book.items()],f)
    dev=data["test"]
    feats,base=job.forward("base",[prompt(prefix,s) for s in dev],Direct(job,w))
    dev_scores=initial_scores(feats,job.u)[0]@w
    dev_rows=book.choose(7,dev,base,dev_scores,bank,targets)
    rows.extend(dict(step=7,**r) for r in dev_rows)
    job.cost.update(events=book.events,cards=len(book.book),storage=(HERE/"private.json").stat().st_size,
                    rounding=sum(i!=j for i,j in zip(base,dev_scores.argmax(1).tolist(),strict=True)))
    job.end(rows)


if __name__=="__main__":
    main()
