"""Evaluate the earlier deployment rule at the score level. Every stream starts empty."""
import time
import sys
import json
from types import SimpleNamespace
from sequence import HERE,stage,CASES,ARMS
import torch
sys.path.insert(0,str(stage(65)))
from exposure import School,support,ROUTES
from revision import cached_block


def archive(device):
    buf={k:[] for k in ("x","v","y")}
    for t in range(7):
        block=cached_block(stage(60),t,device)
        for k in buf:
            buf[k].append(block[k])
        del block
    return tuple(torch.cat(buf[k]) for k in buf)


def before(school,x,v,y):
    if not len(school.r):
        return y[:,None].expand(-1,len(ARMS)),torch.zeros_like(y)
    bank=school.bank
    out=dict(frozen=y,vote=bank.infer(x,v)[0])
    for a,state in school.fit.items():
        out[a]=(x@state.w).argmax(1)
    val,idx=(x@bank.x.T).topk(8,dim=1)
    bits=torch.zeros_like(y)
    for i,a in enumerate(ROUTES):
        threshold=school.r[idx] if a!="median" else school.r.median()
        trusted=(val>=threshold).sum(1)>=2
        out[a]=torch.where(trusted,out["full" if a=="switch" else "mutual"],y)
        bits+=trusted.long()*(1<<i)
    return torch.stack([out[a] for a in ARMS],1),bits


@torch.no_grad()
def main():
    start=time.monotonic()
    assert torch.cuda.device_count()==1
    streams=json.loads((HERE/"inputs.json").read_text())
    x,v,y=archive("cuda")
    assert len(x)==len(v)==len(y)==9048
    config=SimpleNamespace(u=x.new_empty((77,x.shape[1])))
    checks=[]
    with (HERE/"decisions.jsonl").open("x") as fp:
        for (seed,_),batches in zip(CASES,streams,strict=True):
            school=School(config)
            seen=set()
            for t,batch in enumerate(batches):
                assert set(batch)=={"ids","table","receipt"}
                ids=batch["ids"]
                assert len(set(ids))==len(ids) and seen.isdisjoint(ids)
                seen.update(ids)
                xx,vv=x[ids],v[ids]
                result,bits=before(school,xx,vv,y[ids])
                fp.write("".join(json.dumps([seed,t,i,b,*z],separators=(",",":"))+"\n"
                                 for i,b,z in zip(ids,bits.tolist(),result.tolist(),strict=True)))
                mask=support(batch["receipt"],batch["table"],xx.device)
                school.after(xx,vv,mask)
            assert len(seen)==9048
            checks.append({a:s.audit(school.bank) for a,s in school.fit.items()})
            print("replayed",seed,len(seen),round(time.monotonic()-start,1),flush=True)
    done=dict(seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),checks=checks,
              parts=[],cached=len(x),archive=school.bank.footprint(),radius=school.r.numel()*4,
              learned=school.fit["full"].w.numel())
    (HERE/"complete.json").write_text(json.dumps(done)+"\n")


if __name__=="__main__":
    main()
