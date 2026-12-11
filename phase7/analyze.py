"""Post-run scores on frozen held-out inputs plus diagnostics on unlabelled probe discrimination."""
import itertools
import json
import random
from collections import Counter, defaultdict
from statistics import mean
from experiment import ARMS, QUERIES, base, nearby, probes


def separations(opts, evidence):
    sig=[tuple(tuple(pair["outputs_in_option_order"][i]) for pair in evidence) for i in range(len(opts))]
    return sum(left!=right for left,right in itertools.combinations(sig,2))


def main():
    metrics={}
    counts=defaultdict(Counter)
    for d in QUERIES:
        for seq in range(80,88):
            folder=base.ROOT/d/str(seq)
            rows=base.get(folder/"rows.json")
            order=base.ORDERS[seq%4]
            assert len(rows)==5*4*2*4
            for a in ARMS:
                sub=[r for r in rows if r["arm"]==a]
                acc={(t,j):mean(r["correct"] for r in sub if r["stage"]==t and r["task"]==j)
                     for t in range(5) for j in order}
                metrics[a,d,seq]=dict(final=mean(acc[4,j] for j in order),
                    learn=mean(acc[t,j]-acc[t-1,j] for t,j in enumerate(order,1)),
                    forget=mean(max(acc[k,j] for k in range(t,5))-acc[4,j] for t,j in enumerate(order[:3],1)))
                counts[a]["final_exact"]+=sum(r["exact"] for r in sub if r["stage"]==4)
            for stage,j in enumerate(order,1):
                p=folder/f"s{stage}"/"entry.json"
                if not p.exists():
                    continue
                entry=base.get(p)
                rng=random.Random(f"probe-v1/{d}/{seq}/{stage}")
                opts=nearby(entry["actions"]["original"],d,rng)
                assert opts==entry["options"]
                sets=probes(base.cases(d,seq,j,"adapt",4),d,opts,rng)
                target=base.target(d,j)
                for a in ARMS:
                    c=counts[a]
                    act=entry["actions"][a]
                    c["installed_entries"]+=1
                    c["target_available"]+=target in opts
                    c["chosen_exact"]+=act==target
                    packets=base.cases(d,seq+680,j,"audit7",12)
                    program=dict(base.empty(d),default=act)
                    c["same_on_12_independent_inputs"]+=all(base.answer(program,e)==base.objective(d,j,e) for e in packets)
                    if a=="original":
                        continue
                    call=base.get(p.with_name(a+".json"))
                    c["invalid"]+=not call["valid"]
                    for key in ("prompt_tokens","completion_tokens"):
                        c[key]+=call["usage"][key]
                    if sets[a]:
                        c["candidate_pairs_separated"]+=separations(opts,sets[a])
                        c["candidate_pairs_total"]+=len(opts)*(len(opts)-1)//2
    scores={a:{k:mean(m[k] for (arm,_,_),m in metrics.items() if a==arm)
               for k in ("final","learn","forget")} for a in ARMS}
    paired={}
    for ref in ("original","description","random"):
        rng=random.Random(917)
        groups=[[metrics["contrast",d,s]["final"]-metrics[ref,d,s]["final"] for s in range(80,88)] for d in sorted(QUERIES)]
        boot=sorted(mean(x for g in groups for x in rng.choices(g,k=len(g))) for _ in range(4000))
        paired[ref]=[mean(mean(g) for g in groups),boot[99],boot[3899]]
    calls=[json.loads(l) for l in (base.ROOT/"calls.jsonl").read_text().splitlines()]
    print(json.dumps(dict(arms=scores,counts=counts,paired_final=paired,shared_routing_calls=len(calls),
                          routing_input_tokens=sum(r["input_tokens"] for r in calls),
                          routing_output_tokens=sum(r["output_tokens"] for r in calls)),indent=2))


if __name__=="__main__":
    main()
