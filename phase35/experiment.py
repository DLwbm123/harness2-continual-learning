"""Stage 35. Dev-only, no evaluator labels or external services."""
import json
from pathlib import Path
import random
import time
import torch
import torch.nn.functional as F
from adapter import ExpertDelta, logits, select
from engine import Native
from streams import development


def evaluate(scores,y):
    return {"n":len(y),"correct":int((scores.argmax(1)==y).sum()),
            "loss":float(F.cross_entropy(scores,y))}


def main():
    start = time.monotonic()
    dest = Path(__file__).resolve().parent
    groups = list(development())
    items = [i for group in groups for i in group]
    prompts = [r.prompt for r in items]
    source = sum(r.key[0]=="ledger" for r in items)
    assert all(r.key[0]=="warehouse" for r in items[source:])
    model = Native()
    feats,native,tokens = model.collect(prompts)
    frozen = logits(feats,model.head)
    assert torch.isfinite(frozen).all()
    y = torch.tensor([r.answer for r in items],device="cuda")
    rng = random.Random(350)
    torch.manual_seed(350)
    adapter = ExpertDelta().cuda()
    opt = torch.optim.AdamW(adapter.parameters(),lr=0.002,weight_decay=0.01)
    cursor,updates,grad_max = 0,0,0
    before = []
    for group in groups:
        if group[0].key[0]!="ledger":
            break
        end = cursor+len(group)
        with torch.no_grad():
            before.append(logits(select(feats,slice(cursor,end)),model.head,adapter))
        ix = list(range(cursor,end))+rng.sample(range(cursor),min(48,cursor))
        x = select(feats,ix)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(logits(x,model.head,adapter),y[ix])
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(adapter.parameters(),1,error_if_nonfinite=True)
            grad_max = max(float(grad),grad_max)
            opt.step()
            updates+=1
        cursor = end
    assert cursor==source
    torch.save(adapter.state_dict(),dest/"delta.pt")
    restored = ExpertDelta().cuda()
    restored.load_state_dict(torch.load(dest/"delta.pt",map_location="cuda",weights_only=True))
    with torch.no_grad():
        current = torch.cat([logits(select(feats,slice(i,i+64)),model.head,restored)
                             for i in range(0,len(items),64)])
    assert torch.isfinite(current).all()
    reports = dict(train_frozen=evaluate(frozen[:source],y[:source]),
                   train_online=evaluate(torch.cat(before),y[:source]),
                   train_final=evaluate(current[:source],y[:source]),
                   dev_frozen=evaluate(frozen[source:],y[source:]),
                   dev_adapted=evaluate(current[source:],y[source:]),
                   active_experts=len(feats[2][:source].unique()),steps=updates,
                   trainable=sum(p.numel() for p in adapter.parameters()),max_gradient=grad_max,
                   update_norm=float(restored.b.detach().norm()),verification={})
    sub = slice(source,source+32)
    for label,delta,scores in (("off",None,frozen),("on",restored,current)):
        _,online,emitted = model.collect(prompts[sub],delta)
        diff = online-scores[sub]
        err = (diff[:,0]-diff[:,1]).abs()
        reports["verification"][label] = dict(agree=int((emitted==scores[sub].argmax(1)).sum()),
                                             n=len(err),mean_abs_error=float(err.mean()),
                                             max_abs_error=float(err.max()),
                                             emitted=emitted.tolist())
    reports.update(seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),
                   passed=(reports["train_final"]["loss"]<reports["train_frozen"]["loss"]
                           and reports["max_gradient"]>0 and reports["update_norm"]>0
                           and all(x["agree"]>=31 for x in reports["verification"].values())))
    export = dest/"export"
    export.mkdir(exist_ok=True)
    with open(export/"decisions.jsonl","w") as f:
        for i,(row,old,new) in enumerate(zip(items,frozen.tolist(),current.tolist())):
            f.write(json.dumps(dict(key=row.key,observed_step=row.revealed_at,
                       split="train" if i<source else "development",later_action=row.answer,
                       frozen=old,adapted=new))+"\n")
    (export/"summary.json").write_text(json.dumps(reports,indent=2)+"\n")
    print(json.dumps(reports),flush=True)
    (dest/"complete.json").write_text(json.dumps(dict(rows=len(items),passed=reports["passed"])))


if __name__ == "__main__":
    main()
