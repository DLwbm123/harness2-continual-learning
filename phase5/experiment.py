"""Route queries to frozen sequentially acquired actions without exposing their answers."""
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
prev = HERE.parent / ("phase3" if (HERE.parent/"phase3").is_dir() else "trial03")
sys.path.insert(0, str(prev))
import run as base

def resource(local, remote):
    path = HERE.parent / "phase4" / local
    return path if path.exists() else HERE / remote

examples = json.loads(resource("phrases.json","examples.json").read_text())
queries = json.loads((HERE/"queries.json").read_text())
updates = {}
for line in resource("recorded/updates.jsonl","updates.jsonl").read_text().splitlines():
    r = json.loads(line)
    updates[r["domain"], r["sequence"], r["stage"]] = r

def tokens(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))

def lexical(request, bank):
    words = tokens(request)
    scores = [max(len(words & tokens(p))/len(words | tokens(p)) for p in b["examples"]) for b in bank]
    return scores.index(max(scores))+1 if scores and max(scores)>0 else 0

def select(request, bank, cache):
    if not bank:
        return 0, True
    groups = [b["examples"] for b in bank]
    prompt = ("A stored procedure has example requests that it was written to handle. Choose the procedure whose "
              "examples express the same operation and filters as the new request. If none fit, choose 0. "
              "Return only its integer number.\n" +
              json.dumps({"procedures":[dict(number=i,examples=g) for i,g in enumerate(groups,1)],"request":request}))
    if prompt not in cache:
        payload = dict(model="worker", messages=[dict(role="user",content=prompt)],temperature=0,
                       seed=419, max_tokens=12)
        req = urllib.request.Request("http://127.0.0.1:18741/v1/chat/completions",
                                     data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
        for attempt in range(3):
            try:
                with base.OPENER.open(req,timeout=120) as response:
                    obj = json.load(response)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2)
        reply = obj["choices"][0]["message"]["content"].strip()
        use = obj["usage"]
        item = dict(prompt=prompt, reply=reply, input_tokens=use["prompt_tokens"], output_tokens=use["completion_tokens"])
        with (base.ROOT/"calls.jsonl").open("a") as out:
            out.write(json.dumps(item)+"\n")
        cache[prompt] = reply
    reply = cache[prompt]
    valid = bool(re.fullmatch(r"\d+",reply)) and int(reply)<=len(bank)
    return (int(reply) if valid else 0), valid

def stream(domain,seq,cache):
    output = base.ROOT/domain/str(seq)/"rows.json"
    if output.exists():
        return
    rows = []
    bank = []
    for stage in range(5):
        if stage:
            r = updates[domain,seq,stage]
            if r["diag"]["valid"]:
                bank.insert(0, dict(examples=examples[domain][r["task"]][:4],rule=r["proposal"]["parsed"]))
        rules = [b["rule"] for b in bank]
        default = base.empty(domain)
        actions = [default["default"]] + [r["action"] for r in rules]
        for task, phrases in enumerate(queries[domain]):
            packets = base.cases(domain,seq+160,task,"fresh5",3)
            for i,(request,event) in enumerate(zip(phrases,packets)):
                event["request"] = request
                reference = base.objective(domain,task,event)
                target = base.target(domain,task)
                actual = next((n for n,r in enumerate(rules,1) if any(all(t in request.lower() for t in clause) for clause in r["when"])),0)
                semantic, valid = select(request,bank,cache)
                for arm,index in (("literal",actual),("lexical",lexical(request,bank)),("semantic",semantic)):
                    action = actions[index]
                    value = base.answer(dict(default,default=action),event)
                    rows.append(dict(stage=stage,task=task,phrase=i,arm=arm,index=index,action=action,output=value,
                                     correct=value==reference,target_available=target in actions,action_correct=action==target,
                                     valid_choice=valid if arm=="semantic" else True))
    base.save(output,rows)
    print(domain,seq,flush=True)

if __name__ == "__main__":
    cachepath = base.ROOT/"calls.jsonl"
    cache = {r["prompt"]:r["reply"] for r in map(json.loads,cachepath.read_text().splitlines())} if cachepath.exists() else {}
    for seq in range(80,88):
        for domain in examples:
            stream(domain,seq,cache)
    base.save(base.ROOT/"complete.json",dict(streams=24))
