"""Score frozen output after all bulletin calls have finished."""
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
from experiment import ARMS, SITES, base, environment, history, prior, regime


def evaluate(domain, seq, programs):
    folder = base.ROOT/domain/str(seq)
    items = list(environment(domain,seq))
    prompts = []
    for item in items:
        for s in item["order"]:
            rec = base.get(folder/str(item["cycle"])/(s+".json"))
            value = rec["parsed"]
            prompts.append(dict(domain=domain,seq=seq,cycle=item["cycle"],site=s,
                                **value, participation_ok=value["participates"]==(s in item["members"]),
                                status_ok=value["status"]==item["current"][s],
                                tokens_in=rec["usage"]["prompt_tokens"],
                                tokens_out=rec["usage"]["completion_tokens"],seconds=rec["seconds"]))
    results = base.get(folder/"results.json")
    assert [(r["cycle"],r["step"]) for r in results]==[(i,j) for i in range(8,16) for j in range(5)]
    rows = []
    for rec in results:
        cycle, step = rec["cycle"], rec["step"]
        item = items[cycle]
        pending = item["order"][step+1:]
        assert all(set(rec["decisions"][a])==set(pending) for a in ARMS)
        for s in pending:
            current = item["current"][s]
            for stage in (SITES.index(s)%2,SITES.index(s)%2+2):
                action = programs[domain,seq,stage]
                valid = base.valid(dict(action=action,when=[["valid"]]),domain)
                goal = history.vocabulary.task_spec(domain,seq,stage)[2]
                goal[1] = current
                table = history.make_rows(domain,34000+seq,f"{cycle}/{step}/{s}/{stage}")
                target = history.stream.score(goal,base.DOMAINS[domain][0],table)
                ok = {}
                for arm in ARMS:
                    program = base.empty(domain)
                    if valid:
                        program["default"] = history.vocabulary.bind(action,rec["decisions"][arm][s])
                    ok[arm] = base.answer(program,dict(request="",rows=table))==target
                rows.append(dict(domain=domain,seq=seq,regime=regime(seq),cycle=cycle,step=step,
                                 site=s,stage=stage,participates=s in item["members"],
                                 changed=current!=item["old"][s],ok=ok))
    assert len(rows)==240
    return rows, prompts


def counts(rows):
    return dict(n=len(rows),correct={a:sum(r["ok"][a] for r in rows) for a in ARMS},
                fixed={a:sum(r["ok"][a] and not r["ok"]["local"] for r in rows) for a in ARMS},
                harmed={a:sum(not r["ok"][a] and r["ok"]["local"] for r in rows) for a in ARMS})


def contrast(rows, other):
    strata = defaultdict(lambda:defaultdict(int))
    for r in rows:
        strata[r["domain"],r["regime"]][r["seq"]] += int(r["ok"]["conditional"])-int(r["ok"][other])
    rng = random.Random(340)
    samples = [list(group.values()) for group in strata.values()]
    boots = sorted(sum(sum(rng.choices(group,k=len(group))) for group in samples)/len(rows)
                   for _ in range(4000))
    return [sum(map(sum,samples))/len(rows),boots[99],boots[3899]]


def main(dest):
    assert base.get(base.ROOT/"complete.json")==dict(streams=24,calls=2304,queries=5760)
    proposals = map(json.loads,(prior/"proposals.jsonl").read_text().splitlines())
    programs = {(x["domain"],x["sequence"],x["stage"]):x["action"] for x in proposals}
    rows, calls = [], []
    for seq in range(80,88):
        for domain in base.DOMAINS:
            r,c = evaluate(domain,seq,programs)
            rows.extend(r)
            calls.extend(c)
    assert len(rows)==5760 and len(calls)==2304
    result = dict(overall=counts(rows),calls=len(calls),
                  model={k:sum(x[k] for x in calls) for k in
                         ("tokens_in","tokens_out","seconds","participation_ok","status_ok")},
                  comparisons={a:contrast(rows,a) for a in ("local","nearest")})
    for group in ("regime","changed","participates"):
        result[group] = {str(value):counts([r for r in rows if r[group]==value])
                         for value in sorted({r[group] for r in rows})}
    dest.mkdir(parents=True,exist_ok=True)
    base.save(dest/"summary.json",result)
    for name,data in (("calls",calls),("queries",rows)):
        (dest/f"{name}.jsonl").write_text("".join(json.dumps(x)+"\n" for x in data))


if __name__=="__main__":
    main(Path(sys.argv[2]))
