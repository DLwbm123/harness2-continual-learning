"""Offline analyst. Changes refer to cumulative chronological positions, not source indices."""
from setup74 import SEEDS,sequence,ARMS,POLICIES,SAME,HERE,stage
from streams import labels,plans,generate
import math
from collections import Counter
import sys
sys.path.insert(0,str(stage(53)))
from analysislib import save_or_check,stats

PAIRS=tuple(("joint",a) for a in ARMS if a!="joint")+(("rewrite","original"),("rewrite","soft"))


def judge(edits,past,purchased,versions,tables,y):
    d=Counter()
    seen=set()
    for pos,a,b,w in edits:
        assert pos in purchased and 0<=pos<len(past) and pos not in seen
        seen.add(pos)
        assert 0<=a<77 and 0<=b<77 and a!=b and 0<=w<=1
        label=y[past[pos]]
        h=tables[versions[pos]]
        assert h[a]==h[b]==h[label]
        kind="fix" if b==label else ("harm" if a==label else "neutral")
        d[kind]+=1
        d["mass_"+kind]+=w
        d["adopted_"+kind]+=int(w>=.5)
        d["assigned"]+=w
        d["moves"]+=1
    return d


def process(rows,cost,y):
    pos=0
    totals={k:[] for k in ("fine","joint","changed","retained","early","late")}
    quality=[Counter() for _ in range(7)]
    history=[Counter() for _ in range(7)]
    summary=[]
    usage=Counter()
    for s,seed in enumerate(SEEDS):
        past=[]
        versions=[]
        purchased=set()
        score=Counter()
        tables=plans(seed)
        for t,order in enumerate(sequence(seed)):
            num=Counter()
            old,new=tables[t:t+2]
            for idx in order:
                sid,time,i,flags,*prediction=rows[pos]
                assert (sid,time,i)==(seed,t,idx) and len(prediction)==len(ARMS)
                assert all(type(v)==int and 0<=v<77 for v in prediction) and 0<=flags<1<<len(ARMS)
                if not t:
                    assert len(set(prediction))==1
                target=y[i]
                active={a:bool(flags&(1<<j)) for j,a in enumerate(ARMS)}
                assert all(active[k]==active["joint"] for k in SAME)
                if active["joint"]:
                    purchased.add(len(past))
                num.update(active)
                past.append(i)
                versions.append(t)
                fine={}
                q={}
                for a,v in zip(ARMS,prediction,strict=True):
                    fine[a]=int(v==target)
                    q[a]=int(old[v]==old[target] and new[v]==new[target])
                totals["fine"].append(dict(site=target,stratum=0,**fine))
                for k in ("joint","changed" if old[target]!=new[target] else "retained",
                          "early" if t<4 else "late"):
                    totals[k].append(dict(site=target,stratum=0,**q))
                history[t].update(q)
                score.update(q)
                pos+=1
            for a,count in num.items():
                assert count==(len(order) if a=="all" or not t else len(order)//5)
            usage.update(num)
            step=cost["updates"][s][t]
            assert step["observed"]==len(purchased)
            fields=judge(step["changes"],past,purchased,versions,tables,y)
            quality[t].update(fields)
            log=step["detail"]
            if step["changes"]:
                assert log["witnesses"]==len(past)-len(purchased)
                assert all(math.isfinite(x) for x in log["costs"].values())
                assert log["costs"]["joint"]<=log["costs"]["all_off"]+1.e-7
                assert log["check"]<=max(1.e-7,1.e-9*log["costs"]["joint"])
        summary.append(dict(seed=seed,correct=score))
    assert pos==len(rows)==len(SEEDS)*9048
    return totals,history,quality,summary,usage


def score(rows,cost):
    totals,history,quality,series,usage=process(rows,cost,labels())
    out={k:stats(data,ARMS,PAIRS,740) for k,data in totals.items()}
    positive=lambda k:out["joint"]["diff"]["joint-"+k][1]>0
    gates=dict(limited=all(positive(a) for a in ("original","rewrite","all_on","all_off")),
               full=out["joint"]["diff"]["joint-all"][1]>=-.01,
               **{"over_"+k:positive(k) for k in ("scalar","separate","shuffle")})
    return dict(summary=out,history=[dict(correct=v) for v in history],passed=gates,quality=quality,
                series=series,acquired=usage)


if __name__=="__main__":
    save_or_check(HERE,score)
