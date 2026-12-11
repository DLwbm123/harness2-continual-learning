"""Deploy a frozen stream under crossed validation and binding policies."""
import importlib.util
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
prior = HERE.parent/("phase26" if (HERE.parent/"phase26").is_dir() else "trial26")
spec = importlib.util.spec_from_file_location("vocabulary",prior/"experiment.py")
vocabulary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vocabulary)
base, stream = vocabulary.base, vocabulary.stream
ARMS = ("a","b","c","d")
REQUESTS = {"count":"How many records belong to", "sum":"What is the combined signed value for",
            "mean":"What is the arithmetic mean per entry for", "max":"What is the highest value recorded for"}


def make_rows(domain,seq,stage):
    column,statuses,_ = base.DOMAINS[domain]
    rng = random.Random(f"27-table/{domain}/{seq}/{stage}")
    rows = []
    for status,count in zip(statuses,rng.sample(range(2,7),len(statuses))):
        values = [0]+[rng.randint(1,999) for _ in range(count-1)]
        if domain=="ledger":
            values[1::2]=[-v for v in values[1::2]]
        rows.extend({"status":status,column:v} for v in values)
    rng.shuffle(rows)
    return rows


def run(domain,seq,proposals,cache):
    banks={scope:{arm:[] for arm in ARMS} for scope in ("east","west")}
    local,shared = {},{}
    writes = {}
    for stage in range(4):
        meta,_,_ = vocabulary.task_spec(domain,seq,stage)
        scope,code = meta["scope"],meta["code"]
        key = scope,code
        status = vocabulary.grounded_status(domain,meta["learn"])
        if status:
            local[key]=shared[code]=status
        item=proposals[domain,seq,stage]
        action=item["action"]
        legal=base.valid(dict(action=action,when=[["valid"]]),domain)
        writes[stage]={}
        for arm in ARMS:
            allowed = legal if arm in ("c","d") else item["full_valid"]
            assert not allowed or legal
            updated=vocabulary.bind(action,local.get(key) if arm in ("b","d") else shared.get(code)) if allowed else None
            writes[stage][arm]=updated
            if updated:
                banks[scope][arm].insert(0,dict(examples=meta["learn"],rule=dict(action=updated)))
    base.save(base.ROOT/domain/str(seq)/"writes.json",writes)
    for stage in (2,3):
        meta,_,target=vocabulary.task_spec(domain,seq,stage)
        request=f"{REQUESTS[target[0]]} queue {meta['code']} in the {meta['scope']} workspace?"
        packet=dict(request=request,rows=make_rows(domain,seq,stage))
        def evaluate(domain,task,packet):
            return target,stream.score(target,base.DOMAINS[domain][0],packet["rows"])
        stream.acquisition.measure_pair(domain,seq,stage,packet,banks[meta["scope"]],cache,base.ROOT,
                                        f"27/{domain}/{seq}/{stage}",
                                        preparations=dict.fromkeys(ARMS,stream.binding.bind_request),evaluator=evaluate)
    print("completed",domain,seq,flush=True)


if __name__=="__main__":
    proposals={(r["domain"],r["sequence"],r["stage"]):r for r in
               map(json.loads,(HERE/"proposals.jsonl").read_text().splitlines())}
    assert len(proposals)==96
    log=base.ROOT/"calls.jsonl"
    cache={r["prompt"]:r["reply"] for r in map(json.loads,log.read_text().splitlines())} if log.exists() else {}
    for seq in range(80,88):
        for domain in base.DOMAINS:
            run(domain,seq,proposals,cache)
        if seq==80:
            first=[base.get(p) for p in base.ROOT.glob("*/80/*/outcome.json")]
            if len(first)!=24 or not any(r["receipts"] for r in first):
                raise RuntimeError("Incomplete first block or no direct receipt")
    base.save(base.ROOT/"complete.json",dict(groups=48,sessions=192))
