"""Test whether grounded, namespace-specific vocabulary transfers to a new operation."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
prior = HERE.parent/("phase25" if (HERE.parent/"phase25").is_dir() else "trial25")
spec = importlib.util.spec_from_file_location("procedure_stream", prior/"experiment.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
base, stream = previous.base, previous.stream
ARMS = ("current","retrieved","global","scoped")
TEMPLATES = {
    "count": ["Count the entries", "Report the number of rows", "How many records are listed", "Give the row count", "What is the number of entries"],
    "sum": ["Sum the signed values", "Give the net total", "Add up the values with their signs", "Total the numeric column", "What is the net sum"],
    "mean": ["Average all recorded values", "Give the arithmetic mean", "Compute the mean value per row", "Report the average including zero values", "What is the arithmetic average per entry"],
    "max": ["Find the maximum recorded value", "Give the largest value", "Compute the highest individual row value", "Report the maximum", "Which single value is largest"],
}


def task_spec(domain, seq, stage):
    index = seq-80
    scope = ("east","west")[(index+stage%2)%2]
    statuses = base.DOMAINS[domain][1]
    first = index%3
    other = (first + 1 + (index//3)%2)%3
    status = statuses[first if scope=="east" else other]
    code = ("Q7","R4","V9","T6")[index%4]
    ops = list(TEMPLATES)
    op = ops[(index + (scope=="west") + (2 if stage>=2 else 0)) % 4]
    templates = TEMPLATES[op]
    examples = [f"{t} for queue {code}." for t in templates[:4]]
    if stage<2:
        examples[0] += f" In this workspace its rows have status {status}."
        examples[2] += f" Here {code} refers to the {status} records."
    return dict(scope=scope,code=code,learn=examples), f"{templates[4]} for work queue {code}?", [op,status,"any"]


def grounded_status(domain, examples):
    matches = Counter()
    for phrase in examples:
        for status in base.DOMAINS[domain][1]:
            if re.search(r"\b"+re.escape(status)+r"\b",phrase,re.I):
                matches[status]+=1
    if len(matches)==1:
        status,n = next(iter(matches.items()))
        if n>=2:
            return status
    return None


def proposal(path,domain,meta,packets,history,seed):
    prompt = (base.schema(domain)+"Compile the currently requested operation for its workspace. Use past "
              "notes, when provided, to interpret queue names. Aggregation must follow the current requests. "
              +json.dumps(dict(workspace=meta["scope"],queue=meta["code"],current=packets,past_requests=history)))
    item = base.ask(path,prompt,seed)
    return item["action"] if base.valid(item,domain) else None


def bind(action,status):
    if action is None or status is None:
        return action
    return [action[0],status,action[2]]


def run(domain,seq,cache):
    folder=base.ROOT/domain/str(seq)
    if (folder/"evaluations.json").exists():
        return
    notes,local,global_map = {},{},{}
    banks = {arm:{"east":[],"west":[]} for arm in ARMS}
    installed = []
    for stage in range(4):
        meta,_,_ = task_spec(domain,seq,stage)
        scope,code = meta["scope"],meta["code"]
        key = scope,code
        examples = meta["learn"]
        packets = [stream.make_packet(domain,seq,stage,text,f"26-learn-{i}") for i,text in enumerate(examples)]
        path = folder/str(stage)
        seed = 26000 + list(base.DOMAINS).index(domain)*1000 + seq*10 + stage
        current = proposal(path/"current.json",domain,meta,packets,[],seed)
        past = notes.get(key,[])
        retrieved = proposal(path/"retrieved.json",domain,meta,packets,past,seed) if past else current
        anchor = grounded_status(domain,examples)
        if anchor is not None:
            local[key] = global_map[code] = anchor
        choices = dict(current=current,retrieved=retrieved,global_=bind(retrieved,global_map.get(code)),
                       scoped=bind(retrieved,local.get(key)))
        choices["global"] = choices.pop("global_")
        installed.append(dict(stage=stage,scope=scope,code=code,anchor=anchor,local=local.get(key),
                              universal=global_map.get(code),choices=choices))
        for arm,action in choices.items():
            if action:
                banks[arm][scope].insert(0,dict(stage=stage,examples=examples,rule=dict(action=action)))
        notes.setdefault(key,[]).extend(examples)
    source = installed[:2]
    assert all(r["anchor"] and r["anchor"]==r["local"] for r in source)
    assert source[0]["local"]!=source[1]["local"]
    assert all(r["anchor"] is None and r["local"]==source[i]["local"] for i,r in enumerate(installed[2:]))
    base.save(folder/"installed.json",installed)
    rows=[]
    for stage,update in enumerate(installed):
        _,request,target = task_spec(domain,seq,stage)
        packet=stream.make_packet(domain,seq,stage,request,"26-test")
        expected=stream.score(target,base.DOMAINS[domain][0],packet["rows"])
        for arm in ARMS:
            library=banks[arm][update["scope"]]
            action=update["choices"][arm]
            for moment in (("immediate","final") if stage<2 else ("final",)):
                entries=[e for e in library if moment=="final" or e["stage"]<=stage]
                choice,valid=stream.acquisition.chooser.select(request,entries,cache)
                selected=entries[choice-1] if choice else None
                result=selected["rule"]["action"] if selected else base.empty(domain)["default"]
                rows.append(dict(domain=domain,sequence=seq,stage=stage,arm=arm,moment=moment,
                                 target=target,write=action,selected=result,route_valid=valid,
                                 intended=bool(selected and selected["stage"]==stage),
                                 correct=str(previous.prediction(domain,result,packet["rows"]))==expected))
    assert len({(r["stage"],r["arm"],r["moment"]) for r in rows})==len(rows)==24
    base.save(folder/"evaluations.json",rows)
    print("completed",domain,seq,flush=True)


if __name__=="__main__":
    path=base.ROOT/"calls.jsonl"
    cache={r["prompt"]:r["reply"] for r in map(json.loads,path.read_text().splitlines())} if path.exists() else {}
    for sequence in range(80,88):
        for domain in base.DOMAINS:
            run(domain,sequence,cache)
    base.save(base.ROOT/"complete.json",dict(streams=24,updates=96,transfer_cases=48))
