"""Auditable stream order, control choices, and pointwise credit assignment after exit."""
import sys
from collections import Counter,defaultdict
import json
from config import ROOT,HERE,SEEDS,WORLDS,ARMS,stage
from prepare import labels,make
sys.path.insert(0,str(stage(53)))
from analysislib import interval,save_or_check

PAIRS=tuple(("scope",a) for a in ARMS if a!="scope")+(("global","frozen"),("anchor","shared"),
                                                       ("shared","frozen"),("frequent","frozen"))


def pool():
    return defaultdict(lambda:defaultdict(lambda:[0]*(len(ARMS)+1)))


def add(acc,g,k,z):
    values=acc[g][k]
    values[-1]+=1
    for i,x in enumerate(z):
        values[i]+=x


def summary(table):
    def compare(a,b):
        i,j=ARMS.index(a),ARMS.index(b)
        return interval({0:{k:[v[i]-v[j],v[-1]] for k,v in sorted(table.items())}},720)
    return dict(n=sum(v[-1] for v in table.values()),
                correct={a:sum(v[j] for v in table.values()) for j,a in enumerate(ARMS)},
                diff={a+"-"+b:compare(a,b) for a,b in PAIRS})


def judge(s,world):
    def lower(key,name):
        return s[key]["diff"]["scope-"+name][1]
    return dict(fresh=lower("fresh","frozen")>=-.01,
                repeat=all(lower("repeat",k)>0 for k in ("frozen","global")),
                all=all(lower("joint",k)>0 for k in ("vote","frequent")),
                routing=all(lower("joint",k)>0 for k in ("always","single")),
                local=lower("joint","shared")>0,
                revise=all(lower("third",k)>0 for k in ("anchor","separate")),
                mixed_safe=lower("joint","frozen")>=-.01 if world=="mixed" else None)


def replay(rows,cost,y,k):
    agg=pool()
    byseed=pool()
    detail=[]
    for s,seed in enumerate(SEEDS):
        stream,groups,cohort,tables=make(y,seed,WORLDS[k])
        updates=cost["updates"][k*len(SEEDS)+s]
        assert len(updates)==21
        nrooms=0
        owners=[]
        exposure=set()
        times=Counter()
        skills=[]
        for t,batch in enumerate(stream):
            pre,post=tables[t:t+2]
            j=updates[t]["room"]
            fresh=t<7
            assert 0<=j<=nrooms
            codes=Counter()
            used=hits=benefit=harm=0
            for i,index in enumerate(batch["ids"]):
                world,order,block,seq,*values=next(rows)
                assert (world,order,block,seq)==(k,seed,t,index)
                pred=values[:-4]
                gate,best,single,separate=values[-4:]
                assert len(pred)==len(ARMS) and all(type(a)==int and 0<=a<77 for a in pred)
                branch=dict(zip(ARMS,pred))
                z=pred[0]
                codes[z]+=1
                assert -1<=gate<nrooms and -1<=best<nrooms and -1<=single<nrooms and -1<=separate<t
                if not t:
                    assert len(set(pred))==1 and best==-1
                else:
                    assert best>=0 and gate in (-1,best)
                    assert branch["frequent"]==(branch["global"] if z in exposure else z)
                assert branch["shared"]==(branch["global"] if gate>=0 else z)
                assert branch["scope"]==(branch["always"] if gate>=0 else z)
                if single<0:
                    assert branch["single"]==z
                if separate<0:
                    assert branch["separate"]==z
                if gate<0:
                    assert branch["anchor"]==z
                target=y[index]
                true_group=cohort[target]
                fine=[int(a==target) for a in pred]
                old,new=pre[target],post[target]
                joint=[int(pre[a]==old and post[a]==new) for a in pred]
                if gate>=0:
                    used+=1
                    hits+=int(true_group in owners[gate])
                    benefit+=joint[-1]>joint[0]
                    harm+=joint[-1]<joint[0]
                for key in ("joint","fresh" if fresh else "repeat","changed" if old!=new else "retained",
                            "early" if i<8 else "after8"):
                    add(agg,key,target,joint)
                    add(byseed,key,seed,joint)
                if not i:
                    add(agg,"first",target,joint)
                if t>=14:
                    add(agg,"third",target,joint)
                    add(byseed,"third",seed,joint)
                if t>=7 and true_group!=groups[t]:
                    add(agg,"other",target,joint)
                add(agg,"fine",target,fine)
            exposure.update(i for i,f in codes.items() if f*77>len(batch["ids"]))
            assert len(exposure)==updates[t]["observed"]
            if j==nrooms:
                nrooms+=1
                owners.append(set())
                if not fresh:
                    times["split"]+=1
            elif groups[t] not in owners[j]:
                times["wrong_merge"]+=1
            else:
                times["right_merge"]+=1
            assert nrooms==updates[t]["count"]
            owners[j].add(groups[t])
            skills.append(dict(used=used,hits=hits,corrected=benefit,harmed=harm,n=len(batch["ids"])))
        detail.append(dict(seed=seed,rooms=nrooms,merges=dict(times),series=skills,
                       correct={g:dict(zip(ARMS,z[seed][:-1])) for g,z in byseed.items()}))
    s={g:summary(z) for g,z in agg.items()}
    directions={}
    for g,z in byseed.items():
        directions[g]={a:sum(r[-2]>r[i] for r in z.values()) for i,a in enumerate(ARMS[:-1])}
    return dict(summary=s,passed=judge(s,WORLDS[k]),directions=directions,detail=detail)


def score(rows,cost):
    assert len(rows)==len(WORLDS)*len(SEEDS)*9048 and len(cost["updates"])==len(WORLDS)*len(SEEDS)
    prev=json.loads((stage(70)/"recorded"/"summary.json").read_text())
    assert prev["passed"]["fidelity"]
    y=labels()
    it=iter(rows)
    result={w:replay(it,cost,y,k) for k,w in enumerate(WORLDS)}
    assert next(it,None) is None
    return dict(worlds=result,passed={w:x["passed"] for w,x in result.items()})


if __name__=="__main__":
    save_or_check(HERE,score)
