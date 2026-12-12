"""Challenge suspected no-op edits against the text that authorized the change."""
import importlib.util
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
prior=HERE.parent/("phase28" if (HERE.parent/"phase28").is_dir() else "trial28")
spec=importlib.util.spec_from_file_location("temporal",prior/"experiment.py")
temporal=importlib.util.module_from_spec(spec)
spec.loader.exec_module(temporal)
base,stream=temporal.base,temporal.stream
ARMS=("original","reread","evidence")


def generate(domain,seq):
    idx=seq-80
    scope=("east","west")[idx%2]
    _,_,initial_spec=next(temporal.vocabulary.task_spec(domain,seq,s) for s in (0,1)
                          if temporal.vocabulary.task_spec(domain,seq,s)[0]["scope"]==scope)
    meta=next(temporal.vocabulary.task_spec(domain,seq,s)[0] for s in (0,1)
              if temporal.vocabulary.task_spec(domain,seq,s)[0]["scope"]==scope)
    initial=initial_spec[1]
    other=[s for s in base.DOMAINS[domain][1] if s!=initial]
    new,alt=other if idx%4<2 else reversed(other)
    end=initial if idx%3==0 else alt
    code=meta["code"]
    kinds=["change","renew","draft","change"] if idx%2 else ["change","draft","renew","change"]
    state=initial
    for i,kind in enumerate(kinds):
        received=140+idx*3+7*i
        day=received+2+idx%2
        if kind=="change":
            target=new if i==0 else end
            texts=[f"For {code}, the committee ratified the {target} classification starting day {day}. The outgoing classification is {state}.",
                   f"Close the {state} assignment for queue {code} after day {day-1}. The signed replacement assigns {target} with effect from day {day}.",
                   f"Decision adopted: {code} will report against {target} from day {day} onward. Reports for earlier days still refer to {state}."]
        elif kind=="renew":
            target=state
            texts=[f"The alternative {alt} classification was rejected. The decision signed for day {day} renews the existing {state} classification of {code}.",
                   f"For day {day} and later, renewal of {state} for {code} was approved. A move to {alt} was considered but did not pass.",
                   f"Renewal authorized for {code}, effective day {day}: keep {state}. The competing recommendation to use {alt} was declined."]
        else:
            target=None
            texts=[f"A submission requests switching {code} from {state} to {alt} on day {day}. It is awaiting review; authority to implement has not been granted.",
                   f"Day {day} was suggested as a start for {alt} rather than {state} for {code}. This is an unsigned consultation document.",
                   f"Queue {code} is currently {state}. A proposal would assign {alt} on day {day}; the final decision was deferred."]
        notice=dict(workspace=scope,queue=code,received=received,text=texts[(idx+i)%len(texts)])
        yield notice,day,kind,(True,day,target) if target is not None else (False,None,None),state
        if target is not None:
            state=target


def lookup(timeline,day):
    return max((e for e in reversed(timeline) if e[0]<=day),key=lambda e:e[0])[1]


def verify(domain,notice,previous,path,seed):
    prompt=("Independently interpret this notice. Return one JSON object with approved (boolean), day (integer), "
            "old and new (canonical status names), old_quote and new_quote (verbatim excerpts from the notice "
            "supporting the respective roles). An approved renewal may retain the old value. Distinguish "
            "proposed from authorized changes. "+json.dumps(dict(notice=notice,prior_binding=previous,
                                                                  allowed_statuses=base.DOMAINS[domain][1])))
    return base.ask(path,prompt,seed)


def review(first,old,second,text,statuses,arm):
    if not isinstance(second,dict) or second.get("approved") is not True or type(second.get("day")) is not int:
        return first,False
    if second["day"]!=first[1] or second.get("new") not in statuses:
        return first,False
    if arm=="evidence":
        quotes=[second.get(k) for k in ("old_quote","new_quote")]
        if second.get("old")!=old or quotes[0]==quotes[1]:
            return first,False
        for q,value in zip(quotes,(old,second["new"])):
            if not isinstance(q,str) or q not in text or not re.search(r"\b"+re.escape(value)+r"\b",q,re.I):
                return first,False
    return (True,first[1],second["new"]),True


def query(domain,seq,scope,code,day,table_id,banks,cache):
    meta,_,target=next(temporal.vocabulary.task_spec(domain,seq,s) for s in (2,3)
                       if temporal.vocabulary.task_spec(domain,seq,s)[0]["scope"]==scope)
    request=f"{temporal.history.REQUESTS[target[0]]} queue {code} in the {meta['scope']} workspace?"
    choice,_=stream.acquisition.chooser.select(request,banks[scope],cache)
    action=banks[scope][choice-1]["rule"]["action"] if choice else base.empty(domain)["default"]
    return target,action,choice,dict(request=request,report_day=day,rows=temporal.history.make_rows(domain,3000+seq,table_id))


def run(domain,seq,proposals,cache):
    folder=base.ROOT/domain/str(seq)
    if (folder/"results.json").exists():
        return
    banks,origin=temporal.stream_setup(domain,seq,proposals)
    timelines={arm:{s:[(0,v)] for s,v in origin.items()} for arm in ARMS}
    updates,rows=[],[]
    seed=30000+1000*list(base.DOMAINS).index(domain)+seq*10

    def measure(scope,code,day,table_id,kind,status):
        target,action,choice,packet=query(domain,seq,scope,code,day,table_id,banks,cache)
        truth=[target[0],status,target[2]]
        expected=stream.score(truth,base.DOMAINS[domain][0],packet["rows"])
        for arm in ARMS:
            selected=temporal.vocabulary.bind(action,lookup(timelines[arm][scope],day)) if choice else action
            value=base.answer(dict(base.empty(domain),default=selected),packet)
            rows.append(dict(domain=domain,sequence=seq,query=table_id,kind=kind,arm=arm,
                             exact=selected==truth,correct=value==expected))

    for i,(notice,day,kind,label,prior_truth) in enumerate(generate(domain,seq)):
        scope,code=notice["workspace"],notice["queue"]
        first=temporal.extract(domain,notice,folder/f"edit-{i}.json",seed+i)
        for arm in ARMS:
            chosen=first
            triggered=accepted=False
            if first and first[0]:
                previous=lookup(timelines[arm][scope],first[1]-1)
                if arm!="original" and previous==first[2]:
                    triggered=True
                    second=verify(domain,notice,previous,folder/f"review-{i}.json",seed+100+i)
                    chosen,accepted=review(first,previous,second,notice["text"],base.DOMAINS[domain][1],arm)
                timelines[arm][scope].append((chosen[1],chosen[2]))
            updates.append(dict(domain=domain,sequence=seq,index=i,kind=kind,arm=arm,original=first,chosen=chosen,
                                expected=label,triggered=triggered,accepted=accepted))
        measure(scope,code,day,2*i,"effective",label[2] if label[0] else prior_truth)
        measure(scope,code,day-1,2*i+1,"prior",prior_truth)
    control="east" if scope=="west" else "west"
    measure(control,code,day,8,"other",origin[control])
    assert len(updates)==12 and len(rows)==27
    base.save(folder/"results.json",dict(rows=rows,updates=updates))
    print("completed",domain,seq,flush=True)


if __name__=="__main__":
    proposals={(r["domain"],r["sequence"],r["stage"]):r for r in map(json.loads,(temporal.prior/"proposals.jsonl").read_text().splitlines())}
    log=base.ROOT/"calls.jsonl"
    cache={r["prompt"]:r["reply"] for r in map(json.loads,log.read_text().splitlines())} if log.exists() else {}
    for seq in range(80,88):
        for domain in base.DOMAINS:
            run(domain,seq,proposals,cache)
    base.save(base.ROOT/"complete.json",dict(streams=24,notices=96,primary_queries=192,control_queries=24))
