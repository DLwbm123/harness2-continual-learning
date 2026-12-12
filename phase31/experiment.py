"""Resolve a version's effective date by interpreting a quoted interval boundary."""
from datetime import date,timedelta
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
prior=HERE.parent/("phase30" if (HERE.parent/"phase30").is_dir() else "trial30")
spec=importlib.util.spec_from_file_location("previous",prior/"experiment.py")
previous=importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
temporal=previous.temporal
base,stream=temporal.base,temporal.stream
DAY=timedelta(days=1)
ARMS=("direct","guess","compiled")


def notices(domain,seq,scope,code,initial):
    idx=seq-80
    yr=2024+4*(idx%3)
    dates=(date(yr,2,29),date(yr,4,1),date(yr+1,1,1),date(yr+1,6,1))
    states=[s for s in base.DOMAINS[domain][1] if s!=initial]
    if idx%2: states.reverse()
    new,alternative=states
    kinds=("change","renew","draft","change") if idx%2 else ("change","draft","change","renew")
    current=initial
    for i,(kind,day) in enumerate(zip(kinds,dates)):
        old=current
        if kind=="change":
            dest=new if i==0 else (initial if idx%3==0 else alternative)
        elif kind=="renew":
            dest=current
        else:
            dest=next(s for s in states+[initial] if s!=current)
        style=(idx+i+list(base.DOMAINS).index(domain))%3
        last=day-DAY
        if style==0:
            interval=f"The preceding assignment covers all reports through {last} inclusive. Its successor applies immediately after that period."
        elif style==1:
            interval=f"The first report date covered by the incoming assignment is {day}."
        else:
            interval=f"The incoming assignment starts on {day}; {last} is the final reporting day under the preceding assignment."
        if kind=="change":
            decision=f"The signed order assigns {dest} to queue {code}, replacing {old}."
        elif kind=="renew":
            rejected=next(s for s in base.DOMAINS[domain][1] if s!=old)
            decision=f"The signed renewal for {code} retains {dest}. The alternative {rejected} was declined."
        else:
            decision=f"A motion to assign {dest} to {code} instead of {old} has not received approval. The following timetable is only proposed."
        received=day-timedelta(days=4+idx%3)
        notice=dict(workspace=scope,queue=code,received=str(received),text=f"Filed {received}. {decision} {interval}")
        label=(True,day.isoformat(),dest) if kind!="draft" else (False,None,None)
        if label[0]: current=dest
        yield notice,day,label,kind,style,old,current


def parse_date(x):
    try:
        d=date.fromisoformat(x)
        return d if d.isoformat()==x else None
    except (ValueError,TypeError):
        return None


def decode(obj,statuses,compile_boundary=False,text=""):
    if not isinstance(obj,dict) or type(obj.get("approved")) is not bool:
        return None,False
    if not obj["approved"]: return (False,None,None),False
    if obj.get("status") not in statuses: return None,False
    start=parse_date(obj.get("first_day"))
    used=False
    if compile_boundary:
        source=parse_date(obj.get("source_date"))
        quote=obj.get("quote")
        role=obj.get("role")
        if source and isinstance(quote,str) and quote in text and str(source) in quote and role in ("old_last","new_first"):
            if role=="new_first" or source<date.max:
                start=source+DAY if role=="old_last" else source
                used=True
    return ((True,str(start),obj["status"]) if start else None),used


def run(domain,seq,proposals,cache):
    folder=base.ROOT/domain/str(seq)
    if (folder/"results.json").exists(): return
    banks,origin=temporal.stream_setup(domain,seq,proposals)
    scope=("west","east")[seq%2]
    code=temporal.vocabulary.task_spec(domain,seq,0)[0]["code"]
    timeline={a:{s:[("0001-01-01",v)] for s,v in origin.items()} for a in ARMS}
    statuses=base.DOMAINS[domain][1]
    rows,edits=[],[]
    def evaluate(qscope,day,qid,timing,truth):
        target,action,choice,packet=previous.query(domain,seq,qscope,code,str(day),qid,banks,cache)
        packet["rows"]=temporal.history.make_rows(domain,3100+seq,qid)
        objective=[target[0],truth,target[2]]
        expected=stream.score(objective,base.DOMAINS[domain][0],packet["rows"])
        for arm in ARMS:
            status=previous.lookup(timeline[arm][qscope],str(day))
            selected=temporal.vocabulary.bind(action,status) if choice else action
            actual=base.answer(dict(base.empty(domain),default=selected),packet)
            rows.append(dict(domain=domain,sequence=seq,query=qid,timing=timing,arm=arm,exact=selected==objective,correct=actual==expected))
    for i,(notice,day,label,kind,style,old,current) in enumerate(notices(domain,seq,scope,code,origin[scope])):
        prompt=("Interpret the operations notice. Return only one JSON object with approved (boolean), status "
                "(approved incoming row status) and first_day (first effective report day, YYYY-MM-DD). "
                "A renewal can leave the assignment unchanged. For an unapproved proposal use false and nulls. ")
        context=json.dumps(dict(allowed_statuses=statuses,notice=notice))
        seed=31000+1000*list(base.DOMAINS).index(domain)+seq*10+i
        direct=base.ask(folder/f"direct-{i}.json",prompt+context,seed)
        expanded=("Also include source_date (an exact ISO date in the notice), role (old_last for the last day "
                  "of the prior rule or new_first for the first day of the new rule), and quote (a verbatim "
                  "excerpt supporting that date and role). For an unapproved proposal these too may be null. ")
        structured=base.ask(folder/f"structured-{i}.json",prompt+expanded+context,seed)
        for arm in ARMS:
            edit,used=decode(direct if arm=="direct" else structured,statuses,arm=="compiled",notice["text"])
            if edit and edit[0]:
                timeline[arm][scope].append((edit[1],edit[2]))
            edits.append(dict(domain=domain,sequence=seq,index=i,arm=arm,kind=kind,style=style,expected=label,parsed=edit,used_quote=used))
        for j,(delta,timing) in enumerate(((-1,"before"),(0,"on"),(2,"after"))):
            evaluate(scope,day+delta*DAY,i*3+j,timing,old if delta<0 else current)
    control="east" if scope=="west" else "west"
    evaluate(control,day,12,"other",origin[control])
    assert len(rows)==39 and len(edits)==12
    base.save(folder/"results.json",dict(rows=rows,edits=edits))
    print("completed",domain,seq,flush=True)


if __name__=="__main__":
    proposals={(r["domain"],r["sequence"],r["stage"]):r for r in map(json.loads,(temporal.prior/"proposals.jsonl").read_text().splitlines())}
    log=base.ROOT/"calls.jsonl"
    cache={r["prompt"]:r["reply"] for r in map(json.loads,log.read_text().splitlines())} if log.exists() else {}
    for seq in range(80,88):
        for domain in base.DOMAINS:
            run(domain,seq,proposals,cache)
    base.save(base.ROOT/"complete.json",dict(streams=24,notices=96,primary_queries=288))
