"""Apply time-indexed, text-derived bindings to previously learned procedures."""
import importlib.util
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
prior = HERE.parent/("phase27" if (HERE.parent/"phase27").is_dir() else "trial27")
spec = importlib.util.spec_from_file_location("delivery_stream",prior/"experiment.py")
history = importlib.util.module_from_spec(spec)
spec.loader.exec_module(history)
base,stream,vocabulary = history.base,history.stream,history.vocabulary
ARMS = ("fixed","latest","versioned","replay")


def stream_setup(domain,seq,proposals):
    banks={s:[] for s in ("east","west")}
    origin={}
    for stage in range(4):
        meta,_,_=vocabulary.task_spec(domain,seq,stage)
        scope=meta["scope"]
        learned=vocabulary.grounded_status(domain,meta["learn"])
        if learned:
            origin[scope]=learned
        action=proposals[domain,seq,stage]["action"]
        if base.valid(dict(action=action,when=[["ok"]]),domain):
            banks[scope].insert(0,dict(examples=meta["learn"],rule=dict(action=vocabulary.bind(action,origin[scope]))))
    return banks,origin


def scenario(domain,seq):
    idx=seq-80
    scope=("west","east")[idx%2]
    donor=next(vocabulary.task_spec(domain,seq,s) for s in (0,1) if vocabulary.task_spec(domain,seq,s)[0]["scope"]==scope)
    initial=donor[2][1]
    code=donor[0]["code"]
    other=[s for s in base.DOMAINS[domain][1] if s!=initial]
    new,draft=other[::1 if idx%2==0 else -1]
    last=initial if idx%4<2 else draft
    day=10+idx*3
    e1,e2=day+3,day+11
    if idx%2==0:
        texts=[f"Approved amendment for {code}: retain {initial} through day {e1-1}; starting on day {e1}, use {new}.",
               f"A draft proposes changing {code} to {draft} on day {day+7}. It has not been signed off; the operating definition stands.",
               f"Amendment signed. On day {e2}, {code} switches from {new} to {last}."]
    else:
        texts=[f"The board confirmed that {code} will mean {new} beginning day {e1}. Until then it still means {initial}.",
               f"Moving {code} from {new} to {draft} was discussed for day {day+7}. This is a suggestion only; no change has been authorized.",
               f"The new definition for {code} is {last}, effective day {e2}. Approval is final; {new} applies before that date."]
    notices=dict(zip((day,day+5,day+8),texts))
    expected_edits={day:(True,e1,new),day+5:(False,None,None),day+8:(True,e2,last)}
    control="west" if scope=="east" else "east"
    queries=[("pending",day,day,scope),("first_live",e1,e1,scope),
             ("draft_live",day+7,day+7,scope),("archive_original",day+7,day-1,scope),
             ("second_pending",day+8,day+8,scope),("second_live",e2,e2,scope),
             ("archive_first",e2+1,e1+1,scope),("other_workspace",e2+1,e2+1,control)]
    return scope,code,notices,queries,expected_edits


def extract(domain,notice,path,seed):
    statuses=base.DOMAINS[domain][1]
    prompt=("Read this operations notice. Extract an approved binding change as one JSON object with "
            "approved (true or false), day (first effective day as an integer), status (new row status). "
            "For an unapproved proposal set approved to false and the other fields to null. "
            +json.dumps(dict(allowed_statuses=statuses,notice=notice)))
    value=base.ask(path,prompt,seed)
    if not isinstance(value,dict) or type(value.get("approved")) is not bool:
        return None
    if not value["approved"]:
        return False,None,None
    day=value.get("day")
    if type(day) is int and 0<day<=365 and value.get("status") in statuses:
        return True,day,value["status"]
    return None


def replay(domain,scope,code,initial,notes,day,path,seed):
    if not notes:
        return initial
    statuses=base.DOMAINS[domain][1]
    prompt=("A report is being computed using the rules effective on its report day. "
            "Read the original binding and all notices received so far in arrival order. Return only one JSON "
            "object with a status field naming the applicable row status. "
            +json.dumps(dict(workspace=scope,queue=code,initial=initial,notices=notes,report_day=day,allowed_statuses=statuses)))
    obj=base.ask(path,prompt,seed)
    return obj["status"] if isinstance(obj,dict) and obj.get("status") in statuses else initial


def run(domain,seq,proposals,cache):
    folder=base.ROOT/domain/str(seq)
    if (folder/"results.json").exists():
        return
    banks,origin=stream_setup(domain,seq,proposals)
    affected,code,notices,queries,expected_edits=scenario(domain,seq)
    notes={s:[] for s in origin}
    timelines={s:[(0,status)] for s,status in origin.items()}
    latest=origin.copy()
    seed=28000+1000*list(base.DOMAINS).index(domain)+seq*10
    rows,edits=[],[]
    for i,(name,arrival,asof,scope) in enumerate(queries):
        delivered={n["received"] for n in notes[affected]}
        for received,text in sorted(notices.items()):
            if received>arrival or received in delivered:
                continue
            notice=dict(workspace=affected,queue=code,received=received,text=text)
            notes[affected].append(notice)
            edit=extract(domain,notice,folder/f"edit-{i}.json",seed+i)
            if edit and edit[0]:
                timelines[affected].append((edit[1],edit[2]))
                latest[affected]=edit[2]
            edits.append(dict(received=received,parsed=edit))
        stage=next(s for s in (2,3) if vocabulary.task_spec(domain,seq,s)[0]["scope"]==scope)
        _,_,target=vocabulary.task_spec(domain,seq,stage)
        request=f"{history.REQUESTS[target[0]]} queue {code} for the {scope} workspace?"
        choice,_=stream.acquisition.chooser.select(request,banks[scope],cache)
        action=banks[scope][choice-1]["rule"]["action"] if choice else base.empty(domain)["default"]
        applicable=[e for e in timelines[scope] if e[0]<=asof]
        version=max(reversed(applicable),key=lambda e:e[0])[1]
        resolved=replay(domain,scope,code,origin[scope],notes[scope],asof,folder/f"replay-{i}.json",seed+i)
        table=history.make_rows(domain,1000+seq,i)
        truth=target.copy()
        if scope==affected:
            for received,(ok,effective,status) in sorted(expected_edits.items()):
                if ok and received<=arrival and effective<=asof:
                    truth[1]=status
        expected=stream.score(truth,base.DOMAINS[domain][0],table)
        for arm,binding in (("fixed",action[1]),("latest",latest[scope]),("versioned",version),("replay",resolved)):
            selected=vocabulary.bind(action,binding) if choice else action
            value=base.answer(dict(base.empty(domain),default=selected),dict(request=request,rows=table))
            rows.append(dict(domain=domain,sequence=seq,scenario=name,arm=arm,asof=asof,
                             selected=selected,target=truth,correct=value==expected,route=choice))
    for row in edits:
        row["expected"]=expected_edits[row["received"]]
    assert len(edits)==3 and len(rows)==32
    base.save(folder/"results.json",dict(edits=edits,rows=rows))
    print("completed",domain,seq,flush=True)


if __name__=="__main__":
    proposals={(r["domain"],r["sequence"],r["stage"]):r for r in map(json.loads,(prior/"proposals.jsonl").read_text().splitlines())}
    log=base.ROOT/"calls.jsonl"
    cache={r["prompt"]:r["reply"] for r in map(json.loads,log.read_text().splitlines())} if log.exists() else {}
    for sequence in range(80,88):
        for domain in base.DOMAINS:
            run(domain,sequence,proposals,cache)
    base.save(base.ROOT/"complete.json",dict(streams=24,notices=72,queries=192))
