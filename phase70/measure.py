"""Post-process feedback, then compare to the withheld labels. No GPU or model required."""
from sequence import HERE,ROOT,CASES,SEEDS,ARMS,stage
from contrast import Estimate,NAMES
from material import make,labels,plans
from collections import defaultdict
from statistics import mean
import sys
import json
sys.path.insert(0,str(stage(53)))
from analysislib import interval,save_or_check

PAIRS=tuple(("adaptive",a) for a in ARMS if a!="adaptive")+(("full","frozen"),("mutual","full"),
       ("switch","full"),("anchor","full"))
MASKS=("full","mutual","mutual")


def add(table,key,out):
    z=table[key]
    z[-1]+=1
    for i,v in enumerate(out):
        z[i]+=v


def summ(table):
    def compare(a,b):
        i,j=ARMS.index(a),ARMS.index(b)
        return interval({0:{key:[g[i]-g[j],g[-1]] for key,g in sorted(table.items())}},700)
    return dict(n=sum(x[-1] for x in table.values()),
                correct={a:sum(x[j] for x in table.values()) for j,a in enumerate(ARMS)},
                diff={a+"-"+b:compare(a,b) for a,b in PAIRS})


def check(p,b):
    assert len(p)==8 and all(type(i)==int and 0<=i<77 for i in p)
    assert 0<=b<=7
    for i,a in enumerate(MASKS):
        assert p[5+i]==(p[ARMS.index(a)] if b&(1<<i) else p[0])


def errors(series):
    draws={k:[mean(item[k]["mae"] for item in s) for s in series] for k in NAMES}
    return dict(measures={k:dict(mae=mean(draws[k]),bias=mean(item[k]["bias"] for s in series for item in s),
                         direction=sum(item[k]["direction"] for s in series for item in s),
                         decisive=sum(item[k]["decisive"] for s in series for item in s)) for k in NAMES},
                improvement={k:interval({0:{i:[a-b,1] for i,(a,b) in
                             enumerate(zip(draws[k],draws["mixed"],strict=True))}},700) for k in NAMES[:-1]})


def score(rows,cost):
    assert len(rows)==len(CASES)*9048 and cost["cached"]==9048
    assert len(cost["checks"])==len(CASES) and max(max(s.values()) for s in cost["checks"])<2.e-5
    earlier=[]
    with (stage(65)/"recorded"/"decisions.jsonl").open() as f:
        for _ in range(9048):
            earlier.append(json.loads(next(f)))
    y=labels()
    pos=0
    matches={a:0 for a in ARMS}
    def pool():
        return defaultdict(lambda:defaultdict(lambda:[0]*(len(ARMS)+1)))
    fine,order=pool(),pool()
    est=[]
    series=[]
    for seed,rev in CASES:
        tables=plans(rev,15)
        diagnostics=[]
        tally=[]
        uses=[]
        for t,group in enumerate(make(y,seed,rev)):
            pre,post=tables[t:t+2]
            assert group["table"]==pre
            meter=Estimate(tables[t-1] if t else None,pre)
            count=[0]*len(ARMS)
            active=[0]*3
            for i,r in zip(group["ids"],group["receipt"],strict=True):
                s,u,j,b,*p=rows[pos]
                assert (s,u,j)==(seed,t,i)
                check(p,b)
                if not t:
                    assert not b and len(set(p))==1
                if seed==650:
                    v=earlier[pos]
                    assert (t,y[i])==(v["step"],v["target"])
                    for a,q in zip(ARMS,p,strict=True):
                        matches[a]+=q==v[a]
                else:
                    meter.observe(p,r)
                    target=y[i]
                    exact=[int(q==target) for q in p]
                    joint=[int(pre[q]==r and post[q]==post[target]) for q in p]
                    for h in range(3):
                        active[h]+=bool(b&(1<<h))
                    count=[a+c for a,c in zip(count,exact,strict=True)]
                    for g,f in (("joint",joint),("fine",exact),("fresh" if t<7 else "return",joint),
                                ("changed" if r!=post[target] else "retained",joint)):
                        add(fine[g],target,f)
                        add(order[g],seed,f)
                pos+=1
            if t and seed!=650:
                diagnostics.append(meter.evaluate(count))
            tally.append(count)
            uses.append(active)
        if seed!=650:
            est.append(diagnostics)
            series.append(dict(seed=seed,revision=rev,correct=dict(zip(ARMS,order["joint"][seed][:-1])),
                               correct_per_batch=tally,activated=uses,errors=diagnostics))
    assert len(est)==len(SEEDS) and pos==len(rows)
    metrics=errors(est)
    summary={k:summ(d) for k,d in fine.items()}
    blocks={k:summ(d) for k,d in order.items()}
    d=summary["joint"]["diff"]
    gates=dict(fidelity=min(matches.values())/9048>=.99,
               fresh=summary["fresh"]["diff"]["adaptive-frozen"][1]>=-.01,
               returning=summary["return"]["diff"]["adaptive-frozen"][1]>0,
               overall=all(d["adaptive-"+a][1]>0 for a in ("vote","full")),
               contrast=all(metrics["improvement"][k][1]>0 for k in ("match","inverse")))
    gates.update({"over_"+a:d["adaptive-"+a][1]>0 for a in ("mutual","switch","median")})
    return dict(summary=summary,by_order=blocks,passed=gates,agreement=matches,
                estimates=metrics,series=series)


if __name__=="__main__":
    save_or_check(HERE,score)
