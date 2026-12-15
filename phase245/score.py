"""Offline checker. This module and reference annotations must never reach a learner."""
from pathlib import Path
import sys,json,collections,functools,re
R=Path("runs/phase245")
sys.path.insert(0,str(R/"pkg"))
from world import World, literal
from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_checker as official

def lines(path,ids):
    out={}
    with path.open() as f:
        for line in f:
            m=re.search(r'"id"\s*:\s*"(multi_turn_[a-z_]+_\d+)"',line)
            assert m
            if m.group(1) in ids:out[m.group(1)]=json.loads(line)
    assert set(out)==set(ids)
    return out

def readsplit(stage):
    meta=json.loads((R/"private.json").read_text())
    x=json.loads((R/(stage+".json")).read_text())
    entries={}
    for k in ("miss_param","base","miss_func"):
        f="BFCL_v4_multi_turn_"+k+".json"
        reverse={"multi_turn_"+k+"_"+str(meta["private"][a][1]):a
                 for a in x if meta["private"][a][0]==k}
        if not reverse:continue
        items=lines(R/"pkg/bfcl_eval/data/possible_answer"/f,reverse)
        for name,code in reverse.items():
            ground=items[name]["ground_truth"]
            assert len(ground)==len(x[code]["question"])
            entries[code]=(dict(x[code],id=name),ground)
    return entries,meta

def check(e,truth,calls):
    # Keep the official state and response tests. Replace only the upstream
    # eval-based execution function with the same literal sandbox as generation.
    assert len(e["question"])==len(calls)==len(truth)
    for i,ts in enumerate(calls):
        for step in ts:
            for call in step:literal(call)
        for call in truth[i]:literal(call)
    sim=World(e);ref=World(e)
    time_index=[0]
    sim.reveal(0);ref.reveal(0)
    def execute(**kw):
        gold=kw["model_name"].endswith("_ground_truth")
        env=ref if gold else sim
        results=env.apply(kw["func_call_list"])
        if gold:
            time_index[0]+=1
            if time_index[0]<len(calls):
                sim.reveal(time_index[0]);ref.reveal(time_index[0])
        return results,env.instances
    prior=official.execute_multi_turn_func_call
    try:
        official.execute_multi_turn_func_call=execute
        result=official.multi_turn_checker(calls,truth,e,"multi_turn","model")
    finally:official.execute_multi_turn_func_call=prior
    return result

def grade(entries,r):
    key=r["key"];x,y=entries[key];calls=r["calls"]
    result=check(x,y,calls)
    extra=sum(bool(c) and not t for t,c in zip(y,calls))
    blank=sum(bool(t) and not c for t,c in zip(y,calls))
    ok=int(result["valid"])
    return dict(ok=ok,strict=int(ok and not extra),extra=extra,blank=blank,
                positives=sum(map(bool,y)),turns=len(y),first_error=result.get("error_type","ok"),
                acts=sum(len(v) for t in calls for v in t),parse=r["issues"].get("parse",0),
                held=sum(not flag for flag in r["flags"]))

def summary(grades):
    return dict(n=len(grades),**{k:sum(g[k]for g in grades)for k in
        ("ok","strict","extra","blank","positives","turns","parse","held","acts")})
def pilot(folder):
    d,m=readsplit("development")
    for code,(x,y)in d.items():
        r=check(x,y,[[t]if t else []for t in y])
        assert r["valid"],(code,r["error_type"])
    for name in ["basic","decision"]:
        rows=json.loads((folder/(name+".json")).read_text())
        for label,codes in zip(("A","B"),m["aliases"]["pilot"]):
            h=[grade(d,r) for r in rows if r["key"]in codes]
            print(name,label,summary(h),collections.Counter(g["first_error"]for g in h))

if __name__=="__main__":pilot(R/sys.argv[1])
