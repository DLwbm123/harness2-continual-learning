"""Recompute filtering, history identity, actual switches and paired effects using public digits."""
from plan88 import stage,ARMS,READS,STEPS,FIXED,SEEDS,SCENES,COVER,HERE
from material88 import layout,labels
from ledger86 import Ledger,results,tables,accumulate
from collections import Counter
import math
import json
import sys
sys.path.insert(0,str(stage(53)))
from analysislib import interval,save_or_check


def cover(v):
    p=[round(a,11) for a in v]
    total=0.
    for x in sorted(p,reverse=True):
        total+=x
        if total>=COVER:
            break
    return sum(1<<i for i,a in enumerate(p) if a>=min(x,max(p)/9.))


class Filter:
    def __init__(self,counts,hs):
        self.m=m=len(counts)
        self.hs=hs
        self.belief=[[1./m]*m for _ in hs]
        self.mass=[1./len(hs)]*len(hs)
        self.prob=[[(c+.5)/(sum(a)+len(a)*.5) for c in a] for a in counts]

    def step(self,z):
        before=[0.]*self.m
        after=[0.]*self.m
        for i,h in enumerate(self.hs):
            v=[(1.-h)*w+h/self.m for w in self.belief[i]]
            q=[a*row[z] for a,row in zip(v,self.prob)]
            s=sum(q)
            self.belief[i]=[a/s for a in q]
            for j,p in enumerate(v):
                before[j]+=self.mass[i]*p
                after[j]+=self.mass[i]*q[j]
            self.mass[i]*=s
        total=sum(self.mass)
        self.mass=[a/total for a in self.mass]
        a=[r/total for r in after]
        one=1<<max(range(self.m),key=lambda j:round(a[j],11))
        return cover(before),cover(a),one,sum(h*q for h,q in zip(self.hs,self.mass))


def rebuild(it,prev,y,build,task,seed):
    ledger=Ledger(77,COVER)
    for t,b in enumerate(build):
        ledger.start()
        for row in b["ids"]:
            k,s,l,idx,z,mask,dest=next(it)
            original=next(prev)
            assert (k,s,l,idx)==(-1,seed,t,row)
            assert original[:5]==[0,seed,t,row,z] and (mask,dest)==(original[-5],original[-2])
            assert ledger.step(z)[0]==mask
            ledger.examine(z,dest,mask,task[y[row]])
        m=len(ledger.hist)+int(mask<0)
        ledger.finish(mask,dict(n=m,written=[ledger.credit[d] for d in range(m+1)],changes=0,
            solves=0,masks=len(ledger.keys)))
    for _ in range(2748):
        next(prev)
    return ledger.hist,[a.most_common(1)[0][0] for a in ledger.sources]


def deploy(it,y,idx,k,seed,hist,names,task,maps,table,meta,expected):
    full=Ledger(77,COVER)
    short=Ledger(77,COVER)
    full.hist=short.hist=hist
    full.start()
    mixed=Filter(hist,STEPS)
    fixed=Filter(hist,(FIXED,))
    switches=0
    last=None
    count=Counter()
    correct=Counter()
    buckets={a:Counter() for a in ("switch","near","steady","first")}
    used=set()
    before,after=maps
    expected[f"input_{seed}_{k}"]=len(idx)
    if seed==SEEDS[0]:
        expected[f"check_{seed}_{k}"]=len(idx)
    for t,i in enumerate(idx):
        a,s,n,j,*values=next(it)
        assert (a,s,n,j)==(k,seed,t,i) and len(values)==len(ARMS)+len(READS)+2
        pred=values[:len(ARMS)]
        assert all(type(q)==int and 0<=q<77 for q in pred)
        z=pred[0]
        if t%32==0:
            short.start()
        pre,post,one,rate=mixed.step(z)
        left,right,_,_=fixed.step(z)
        joint=pre|post
        paths=[full.step(z)[0],short.step(z)[0],one,pre,post,left|right,joint]
        assert paths==values[len(ARMS):-2],(k,seed,t,paths,values[len(ARMS):-2])
        saved,ref=values[-2:]
        assert abs(rate-saved)<1e-8
        used.add(joint)
        if seed==SEEDS[0]:
            assert 0<=ref<77
            count.update(check=1,equal=int(ref==pred[-1]))
        else:
            assert ref==-1
        for h,mask in zip(READS,paths):
            if mask<=0:
                assert pred[ARMS.index(h)]==pred[int(mask==0)]
        label=y[j]
        actual=task[label]
        if last is None or last!=actual:
            since=0
            switches+=int(last is not None)
        else:
            since+=1
        last=actual
        bucket="first" if not switches else "switch" if not since else "near" if since<4 else "steady"
        verdict=[int((before[q],after[q])==(before[label],after[label])) for q in pred]
        source=any(joint&(1<<r) and name==actual for r,name in enumerate(names))
        current=dict(n=1,size=joint.bit_count(),covered=int(source),rate=saved,
                     revised=verdict[-1],all=verdict[2],history=verdict[3])
        count.update(current)
        buckets[bucket].update(current)
        correct.update(dict(zip(ARMS,verdict)))
        for name in ("joint",bucket):
            accumulate(table,name,label,verdict)
        accumulate(table,"fine",label,[int(q==label) for q in pred])
    assert len(used)==meta["used"] and count["n"]==2748 and buckets["switch"]["n"]==switches
    return dict(count=count,correct=correct,by_age=buckets,seed=seed)


def grade(s,w):
    def lo(a):
        return s["joint"]["diff"]["adaptive-"+a][1]
    ok=lo("frozen")>0
    if w in ("whole","short"):
        ok=ok and all(lo(a)>0 for a in ("shared","all","history","reset"))
    else:
        ok=ok and all(lo(a)>=-.01 for a in ("shared","all"))
    return dict(primary=ok,**{a:lo(a)>0 for a in ("one","prior","posterior","fixed","initial")})


def score(rows,cost):
    it=iter(rows)
    prev=map(json.loads,(stage(86)/"recorded"/"decisions.jsonl").open())
    meta=iter(cost["streams"])
    expected={}
    sources={w:tables(ARMS) for w in SCENES}
    series={w:[] for w in SCENES}
    y=labels()
    for seed in SEEDS:
        build,orders,task,maps=layout(y,seed)
        hist,names=rebuild(it,prev,y,build,task,seed)
        for k,w in enumerate(SCENES):
            series[w].append(deploy(it,y,orders[k],k,seed,hist,names,task,maps,sources[w],next(meta),expected))
    assert next(it,None) is None and next(meta,None) is None
    assert {q["name"]:q["n"] for q in cost["parts"]}==expected and len(cost["parts"])==len(expected)
    worlds={}
    for w in SCENES:
        # The first run may have only one source intent. Keep its counts without an interval.
        sources[w].pop("first",None)
        summary=results(sources[w],ARMS,880,interval,"adaptive")
        p=grade(summary,w)
        total=Counter()
        by_age={a:Counter() for a in ("first","switch","near","steady")}
        for record in series[w]:
            total.update(record["count"])
            for k,v in record["by_age"].items():
                by_age[k].update(v)
        assert total["check"]==2748
        p["fidelity"]=total["equal"]>=.99*total["check"]
        worlds[w]=dict(summary=summary,passed=p,count=total,by_age=by_age,records=series[w])
    ok=all(r["passed"]["fidelity"] for r in worlds.values())
    return dict(worlds=worlds,passed=dict(fidelity=ok,primary=ok and all(v["passed"]["primary"] for v in worlds.values())))


if __name__=="__main__":
    save_or_check(HERE,score)
