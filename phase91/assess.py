"""Check renewal using only published counts. Keep the older rule and the new one separate."""
from plan91 import HERE,stage,SEEDS,N,K,ARMS,WAYS,scope,partial,widen
from material87 import targets,order,DOMAIN
from ledger86 import tables,accumulate,Ledger,results
from case87 import COVER
from collections import Counter,defaultdict
import sys
sys.path.insert(0,str(stage(53)))
from analysislib import interval,save_or_check


def validate(note,hist,stored,release):
    codes=[scope(c) for c in note["counts"]]
    assert note["support"]==codes
    assert len(hist)==len(codes)
    assert [sum(h) for h in hist]==[sum(q) for q in note["counts"]]
    touched=[i for i,n in enumerate(note["written"][1:]) if n]
    assert [e["room"] for e in note["edits"]]==touched
    for e in note["edits"]:
        j=e["room"]
        stored[j].append(note["written"][j+1])
        per=[]
        for n,h in zip(stored[j],e["counts"],strict=True):
            c=[0]*K
            for i,x in h:
                assert 0<=i<K and x>0 and not c[i]
                c[i]=x
            assert n==sum(c)
            per.append(c)
        allowed=widen(codes[j],per)
        assert e["allow"]==allowed
        for way in WAYS:
            avail=set(allowed[way])-set(codes[j])
            positions=sum(c[i] for c in per for i in avail)
            assert 0<=e["changes"][way]<=positions
            release[way].update(edits=1,extra=len(avail),changes=e["changes"][way],
                                touched=int(e["changes"][way]>0))
    return codes


def evaluate(reader,trace,seed,y,coarse,fine,expected,release):
    plan,names,versions=order(y,seed,"pair")
    ledger=Ledger(K,COVER)
    codes=[]
    events=defaultdict(Counter)
    stored=defaultdict(list)
    for t,(b,note) in enumerate(zip(plan["batches"],trace,strict=True)):
        ids=b["ids"]
        expected[f"input_{seed}_{t}"]=len(ids)
        if seed==SEEDS[0] and t:
            expected[f"check_{t}"]=len(ids)
        batch=[next(reader) for _ in ids]
        z=[r[3] for r in batch]
        ledger.start()
        base=[ledger.step(x)[0] for x in z]
        keys=partial(z,base,codes)[1]
        before,after=versions[t:t+2]
        for j,r,a,key in zip(ids,batch,base,keys,strict=True):
            assert r[:3]==[seed,t,j]
            p=dict(zip(ARMS,r[3:-4],strict=True))
            assert all(type(v)==int and 0<=v<K for v in p.values())
            old,admit,dest,ref=r[-4:]
            assert (old,admit)==(a,key)
            assert (0<=ref<K) if seed==SEEDS[0] else (ref==-1)
            if admit<0:
                assert len(set(p.values()))==1
            if admit==0:
                assert len(set(p[e] for e in ARMS if e!="frozen"))==1
            g=y[j]
            source=DOMAIN[g]
            ledger.examine(p["frozen"],dest,a,source)
            group=["all","new" if t<10 else "repeat"]
            if t>=10:
                group+=["second" if t<20 else "third","main" if source==names[t] else "extra"]
            good={k:int((before[v],after[v])==(before[g],after[g])) for k,v in p.items()}
            exact=[int(v==g) for v in p.values()]
            for h in group:
                accumulate(coarse,h,source,list(good.values()))
                accumulate(fine,h,g,list(good.values()))
                accumulate(coarse,"exact_"+h,source,exact)
                row=events[h]
                row.update(good)
                row.update(n=1,check=int(ref>=0),same=int(p["renew"]==ref),
                           changed=int(p["renew"]!=p["safe"]),rescued=int(good["renew"]>good["safe"]),
                           harmed=int(good["renew"]<good["safe"]))
        ledger.finish(base[-1],note)
        codes=validate(note,ledger.hist,stored,release)
    return dict(seed=seed,events=events)


def score(rows,cost):
    it=iter(rows)
    y=targets()
    coarse,fine=tables(ARMS),tables(ARMS)
    release=defaultdict(Counter)
    expected={}
    histories=[evaluate(it,trace,seed,y,coarse,fine,expected,release)
               for seed,trace in zip(SEEDS,cost["traces"],strict=True)]
    assert next(it,None) is None
    assert len(cost["parts"])==len(expected) and {q["name"]:q["n"] for q in cost["parts"]}==expected
    events=defaultdict(Counter)
    for h in histories:
        for name,c in h["events"].items():
            events[name].update(c)
    assert events["all"]["check"]==N and events["all"]["n"]==N*len(SEEDS)
    summary=results(coarse,ARMS,910,interval,"renew")
    sensitivity=results(fine,ARMS,910,interval,"renew")
    prior=results({k:v for k,v in coarse.items() if k in ("second","third","repeat")},ARMS,910,interval,"safe")
    def lo(g,a):
        return summary[g]["diff"]["renew-"+a][1]
    ok=events["all"]["same"]>=.99*N
    replicate=all(prior[g]["diff"]["safe-"+a][1]>0 for g,a in
                  (("second","original"),("repeat","original"),("repeat","near"),("repeat","shared")))
    tests=dict(fidelity=ok,new=lo("new","frozen")>=-.01,early=lo("second","safe")>=-.01,
               late=lo("third","safe")>0 and lo("third","open")>=-.01,
               repeat=lo("repeat","safe")>0 and lo("repeat","near")>0)
    tests.update(primary=all(tests.values()),replicate=ok and replicate,
                 separate=ok and all(lo("repeat",a)>0 for a in ("pooled","once")))
    by_domain={k:dict(v) for k,v in coarse.items() if k in ("second","third","repeat")}
    return dict(summary=summary,sensitivity=sensitivity,prior=prior,events=events,by_domain=by_domain,
                histories=histories,release=release,passed=tests)


if __name__=="__main__":
    save_or_check(HERE,score)
