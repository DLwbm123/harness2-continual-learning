from branches import (ALPHABET,Job,Bank,check,prompt,stage,HERE,initial_scores,base_state,
                      support,initial,Candidate,ARMS,EXTRA,Add,Apply,Change)
import torch
import time
import json


@torch.no_grad()
def main():
    data=json.loads((stage(58)/"inputs.json").read_text())
    prefix=check(data)
    job=Job(HERE,ALPHABET)
    # Sort the read-only reconstruction, independent of the native kernel's slot order.
    original=job.model.topk
    def ordered(*args,**kwargs):
        weights,idx,other=original(*args,**kwargs)
        order=weights.argsort(dim=1,descending=True,stable=True)
        return weights.gather(1,order),idx.gather(1,order),other
    job.model.topk=ordered
    bank=Bank()
    model=Candidate(job.u.device)
    train=[]
    route,features,targets=[],[],[]
    job.cost.update(updates=[],branches={},learner=0.,projection_bytes=4*model.proj.fixed.numel())
    for t,block in enumerate(data["train"]):
        feats,y=job.forward(f"history{t}",[prompt(prefix,r["text"]) for r in block])
        torch.cuda.synchronize()
        begin=time.monotonic()
        x,v=initial_scores(feats,job.u)
        h=base_state(feats)
        rms=(h.square().mean(1,keepdim=True)+1.e-6).sqrt()
        ids,z=feats[2].long(),feats[3].float()/rms[:,:,None]
        assert len(x)==len(block) and z.isfinite().all() and ids.shape==(len(x),8)
        sorted_ids=ids.sort(1).values
        assert (sorted_ids[:,1:]!=sorted_ids[:,:-1]).all()
        assert not (HERE/f"scale{t}.pt").exists()
        torch.save(rms.cpu(),HERE/f"scale{t}.pt")
        del feats,h
        pred={a:y for a in ARMS}
        if t:
            pred["vote"]=bank.infer(x,v)[0].tolist()
            actual,trial=model.predict(x,v,ids,z)
            pred.update({a:r.tolist() for a,r in actual.items()})
        rows=[dict(step=t,**{a:pred[a][j] for a in ARMS}) for j in range(len(x))]
        mask=support([r["receipt"] for r in block],data["tables"][t],x.device)
        if t:
            model.observe(mask,actual["shared"],trial)
        bank.add(x,mask,v)
        current=torch.arange(len(train),len(train)+len(x),device=x.device)
        now=initial(bank,t,current)
        for r,g in zip(rows,now.tolist(),strict=True):
            r["early"]=g
        train.extend(rows)
        targets.append(now)
        route.append(ids)
        features.append(z)
        info=model.learn(bank.x,bank.v,torch.cat(targets),torch.cat(route),torch.cat(features))
        job.cost["updates"].append(info)
        torch.cuda.synchronize()
        job.cost["learner"]+=time.monotonic()-begin
        print("installed",t,info["ids"],flush=True)
    job.cost.update(archive=bank.footprint(),shared=model.shared.numel(),
                    history_extra_bytes=sum(q.numel()*q.element_size() for q in route+features+targets))
    qs=[prompt(prefix,text) for text in data["test"]]
    end=[dict(step=7) for _ in qs]
    for a in ARMS:
        edit=None
        if a=="vote":
            edit=Apply(bank,a,job)
        elif a=="shared":
            edit=Change(model.shared,job.b)
        elif a in EXTRA:
            edit=Add(model,a,job)
        feats,y=job.forward(a,qs,edit)
        if a in EXTRA:
            assert len(edit.branches)==len(y)
            job.cost["branches"][a]=sum(edit.branches)
        for r,i in zip(end,y,strict=True):
            r[a]=i
        del feats
    job.end(train+end)


if __name__=="__main__":
    main()
