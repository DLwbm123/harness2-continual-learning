"""Measure independent agent deliveries under temporal compilation and raw-note replay."""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
prior = HERE.parent/("phase28" if (HERE.parent/"phase28").is_dir() else "trial28")
spec = importlib.util.spec_from_file_location("temporal",prior/"experiment.py")
temporal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(temporal)
base,stream = temporal.base,temporal.stream
vocabulary = temporal.vocabulary
REQUEST = {"sum":"Calculate the net total", "count":"Return the record count",
           "mean":"Find the arithmetic average across all entries", "max":"Report the greatest row value"}


def environment(domain,seq):
    scope,code,_,queries,edits=temporal.scenario(domain,seq)
    first,draft,last=sorted(edits)
    offset=65+seq%5
    origin=vocabulary.task_spec(domain,seq,next(i for i in (0,1) if vocabulary.task_spec(domain,seq,i)[0]["scope"]==scope))[2][1]
    new,end=edits[first][2],edits[last][2]
    suggestion=next(s for s in base.DOMAINS[domain][1] if s not in (origin,new))
    date1,date2=edits[first][1]+offset,edits[last][1]+offset
    if seq%2:
        texts=[f"Release decision, queue {code}. The signed change assigns {new} as of day {date1}. Reports through day {date1-1} still use {origin}.",
               f"For consultation only: the proposed {suggestion} classification for {code} is awaiting authorization. Existing reports continue under the signed definition.",
               f"Final sign-off has been recorded for {code}. Replace {new} with {end} for reporting periods beginning with day {date2}."]
    else:
        texts=[f"Implementation bulletin for {code}. Day {date1} is the first reporting day covered by the approved {new} classification. The previous classification is {origin}.",
               f"The committee circulated a possible {suggestion} classification for {code}. Approval is outstanding. This circulation carries no effective change.",
               f"The revision from {new} to {end} for {code} was ratified today. Use {end} from day {date2}, inclusive."]
    notices=[dict(workspace=scope,queue=code,received=d+offset,text=t) for d,t in zip((first,draft,last),texts)]
    expected=[(True,date1,new),(False,None,None),(True,date2,end)]
    parity=((seq-80)//2)%2
    tests=[(n,arr+offset,day+offset,s) for i,(n,arr,day,s) in enumerate(queries) if i%2==parity]
    return notices,expected,tests


def run(domain,seq,proposals,cache):
    folder=base.ROOT/domain/str(seq)
    banks,origin=temporal.stream_setup(domain,seq,proposals)
    notices,labels,tests=environment(domain,seq)
    affected,code=notices[0]["workspace"],notices[0]["queue"]
    timeline=[(0,origin[affected])]
    delivered=[]
    edits=[]
    seed=29000+1000*list(base.DOMAINS).index(domain)+seq*10
    for task,(name,arrival,asof,scope) in enumerate(tests):
        while len(delivered)<len(notices) and notices[len(delivered)]["received"]<=arrival:
            index=len(delivered)
            notice=notices[index]
            parsed=temporal.extract(domain,notice,folder/f"edit-{index}.json",seed+index)
            if parsed and parsed[0]:
                timeline.append((parsed[1],parsed[2]))
            delivered.append(notice)
            edits.append(parsed)
        visible=delivered[:] if scope==affected else []
        raw=temporal.replay(domain,scope,code,origin[scope],visible,asof,folder/f"replay-{task}.json",seed+task)
        dated=origin[scope]
        if scope==affected:
            dated=max((e for e in reversed(timeline) if e[0]<=asof),key=lambda e:e[0])[1]
        paired_banks={}
        for arm,status in (("a",raw),("b",dated)):
            paired_banks[arm]=[dict(examples=e["examples"],rule=dict(action=vocabulary.bind(e["rule"]["action"],status))) for e in banks[scope]]
        stage=next(s for s in (2,3) if vocabulary.task_spec(domain,seq,s)[0]["scope"]==scope)
        _,_,target=vocabulary.task_spec(domain,seq,stage)
        packet=dict(request=f"{REQUEST[target[0]]} for queue {code} in workspace {scope}, using the rules effective on report day {asof}.",
                    rows=temporal.history.make_rows(domain,2000+seq,task),report_day=asof,
                    original_status=origin[scope],notices=visible)
        truth=target.copy()
        if scope==affected:
            for ok,date,value in labels[:len(delivered)]:
                if ok and date<=asof:
                    truth[1]=value
        def evaluate(domain,task,packet):
            return truth,stream.score(truth,base.DOMAINS[domain][0],packet["rows"])
        base.save(folder/f"case-{task}.json",dict(scenario=name,target=truth))
        stream.acquisition.measure_pair(domain,seq,task,packet,paired_banks,cache,base.ROOT,f"29/{domain}/{seq}/{task}",
                                        preparations=dict.fromkeys(paired_banks,stream.binding.bind_request),evaluator=evaluate)
    assert len(edits)==3
    base.save(folder/"updates.json",dict(parsed=edits,expected=labels))
    print("completed",domain,seq,flush=True)


if __name__=="__main__":
    proposals={(r["domain"],r["sequence"],r["stage"]):r for r in map(json.loads,(temporal.prior/"proposals.jsonl").read_text().splitlines())}
    log=base.ROOT/"calls.jsonl"
    cache={r["prompt"]:r["reply"] for r in map(json.loads,log.read_text().splitlines())} if log.exists() else {}
    for sequence in range(80,88):
        for domain in base.DOMAINS:
            run(domain,sequence,proposals,cache)
        if sequence==80:
            first=[base.get(p) for p in base.ROOT.glob("*/80/*/outcome.json")]
            assert len(first)==24 and any(r["receipts"] for r in first),"Initial sessions incomplete or missing all receipts"
    base.save(base.ROOT/"complete.json",dict(pairs=96,sessions=192,streams=24))
