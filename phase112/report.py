"""Paired macro scores. Subjects are fixed; presentations and orders aren't new questions."""
from evaluate import *
import csv
from itertools import chain

SEED=112812
@lru_cache(None)
def bootstrap(n):
    q=np.random.default_rng(SEED+n)
    # Sampling support groups preserves all permutations and perfect matching.
    reps=q.multinomial(R,np.full(R,1./R),size=4000).astype(float)/R
    items=q.multinomial(n,np.full(n,1./n),size=(4000,G)).astype(float)/(G*n)
    return items,reps

def interval(v):
    assert v.ndim==3 and v.shape[:2]==(R,G) and np.isfinite(v).all()
    n=v.shape[-1]
    w,s=bootstrap(n)
    q=np.einsum("rgi,gi->r",w,v.mean(0))
    reps=np.einsum("ar,r->a",s,v.mean((1,2)))
    def bounds(x):return np.sort(x)[[99,3899]].tolist()
    return dict(mean=float(v.mean()),item=bounds(q),support=bounds(reps),
                subjects=v.mean((0,2)).tolist(),repeats=v.mean((1,2)).tolist())

def section(a,b,mode):
    # All native scalars except counts and coverage are percentages or percentage points.
    v=a["correct"][mode].astype(float)*(100./int(a["repeat"]))
    same=b["correct"][mode].astype(float)*(100./int(b["repeat"]))
    # r,h,g,k,arm,item
    assert np.allclose(v[:,0,:,:,CURRENT],v[:,0,:,:,INDEPENDENT])
    z=v[:,:,:,0]
    mean=v[:,:,:,1:].mean(3)
    tiny=v[:,:,:,1:5].mean(3)
    adj=mean-z
    common=mean[:,-1]
    def comp(k,l):return common[:,:,k]-common[:,:,l]
    def longer(x,k):return x[:,3,:,k]-x[:,1,:,k]
    eff={
        "current_independent":comp(CURRENT,INDEPENDENT),
        "current_harness":comp(CURRENT,HARNESS),
        "current_frozen":comp(CURRENT,FROZEN),
        "current_pool":comp(CURRENT,FIXED),
        "current_null":comp(CURRENT,NULL),
        "harness_pool":comp(HARNESS,FIXED),
        "independent_harness":comp(INDEPENDENT,HARNESS),
        "pool_frozen":comp(FIXED,FROZEN),
        "local_rule":comp(LOCAL,LOCAL0),
        "routing_gap":comp(CURRENT,INDEPENDENT)-comp(LOCAL,LOCAL0),
        "early_rule":tiny[:,3,:,CURRENT]-tiny[:,3,:,INDEPENDENT],
        "last_rule":v[:,3,:,-1,CURRENT]-v[:,3,:,-1,INDEPENDENT],
        "zero_rule":z[:,3,:,CURRENT]-z[:,3,:,INDEPENDENT],
        "adjusted_rule":adj[:,3,:,CURRENT]-adj[:,3,:,INDEPENDENT],
        "current_longer":longer(mean,CURRENT),
        "current_adjusted":longer(adj,CURRENT),
        "independent_adjusted":longer(adj,INDEPENDENT),
        "additional_gain":longer(adj,CURRENT)-longer(adj,INDEPENDENT),
        "additional_raw":longer(mean,CURRENT)-longer(mean,INDEPENDENT),
        "local_longer":longer(adj,LOCAL),
        "current_128_less_zero":v[:,3,:,-1,CURRENT]-z[:,3,:,CURRENT]}
    equal=common-same[:,3,:,1:].mean(2)
    for k in (CURRENT,INDEPENDENT,LOCAL,HARNESS):
        eff["volume_"+ARMS[k]]=equal[:,:,k]
    eff["volume_interaction"]=equal[:,:,CURRENT]-equal[:,:,INDEPENDENT]
    old=a["keep"][mode]*100./int(a["repeat"])
    final=a["retained"][mode]*100./int(a["repeat"])
    change=final-old
    retention={}
    for j in USED:
        retention[ARMS[j]]=dict(first=float(old[:,:,:,j].mean()),
                    end=float(final[:,:,:,j].mean()),
                    diff=interval(change[:,:,:,j].mean(1)),
                    earliest=interval(change[:,0,:,j]),
                    flips=a["swaps"][mode,:,j].sum(0).tolist())
    eff["old_delta"]=change[:,:,:,CURRENT].mean(1)-change[:,:,:,INDEPENDENT].mean(1)
    # Supplementary fixed-budget endpoint. Each subject appears at every position
    # equally often. The last domain has no later steps, so its final is its 128 score.
    end=(final.sum(1)+v[:,3,:,-1])/G
    endpoint={ARMS[j]:dict(accuracy=float(end[:,:,j].mean()),
                     by_subject=end[:,:,j].mean((0,2)).tolist(),
                     current_minus=interval(end[:,:,CURRENT]-end[:,:,j])) for j in USED}
    assert all(np.isclose(endpoint[ARMS[j]]["accuracy"],
               .75*retention[ARMS[j]]["end"]+.25*v[:,3,:,-1,j].mean()) for j in USED)
    out={k:interval(x) for k,x in eff.items()}
    def both(field,cut=0.):
        return all(field[axis][0]>cut for axis in ("item","support"))
    speed=both(out["current_independent"]) and both(out["additional_gain"])
    held=all(retention["current"]["diff"][axis][0]>=-1 for axis in ("item","support"))
    route=a["coverage"][mode].mean((0,2,4))*100./int(a["repeat"])
    return dict(effects=out,endpoint=endpoint,passes=dict(speed=speed,retain=held,joint=held and speed),
            retention=retention,curves=v.mean((0,2,5)).tolist(),route=route.tolist(),
            matched=same[:,3].mean((0,1,4)).tolist(),
            coverage_counts=a["exposure"][mode].tolist(),
            switches_by_original=a["byroute"][mode].tolist(),
            matched_route=(b["coverage"][mode,:,3].mean((0,1,3))*100./int(b["repeat"])).tolist())

def analyze(sets):
    return {s:{m:section(sets[i,False],sets[i,True],j)
                   for j,m in enumerate(MODES)} for i,s in enumerate(("development","confirmation"))}

def expand(table):
    for s,v in table.items():
        for m,c in v.items():
            for h,curves in enumerate(c["curves"]):
                for j,values in enumerate(curves):
                    for i,x in enumerate(values):
                        yield [s,m,h,BUDGETS[j],ARMS[i],round(x,8),
                                "" if not j or i not in [1,2,3,5] else round(c["route"][h][j-1],8)]
            for j,values in enumerate(c["matched"]):
                for i,x in enumerate(values):
                    yield [s,m,"1_repeated_3",BUDGETS[j],ARMS[i],round(x,8),
                            "" if not j or i not in [1,2,3,5] else round(c["matched_route"][j-1],8)]

def prior():
    return {(s,m):dict(np.load(DIR/f"derived{s}{int(m)}.npz",allow_pickle=False))
            for m in (False,True) for s in range(2)}

def print_main(table):
    for s,v in table.items():
        c=v["continuous"]
        print(s,c["passes"])
        for name,f in c["effects"].items():
            print(name,*np.round([f["mean"],*f["item"],*f["support"]],3))
        for name in ("diff","earliest"):
            z=c["retention"]["current"][name]
            print("old",name,*np.round([z["mean"],*z["item"],*z["support"]],3))
        print(np.round(np.array(c['curves'])[3,1:].mean(0),3))

def audit_table(d,key,table,ref):
    from diagnose import diagnose,movement
    table["audit"]=dict(objective=diagnose(d,ref),
                  workflow_counts=np.bincount(d["path"].flatten(),minlength=4).tolist(),
                  on_completion=np.bincount(d["path"][:,-1],minlength=4).tolist(),
                  movement={tag:movement(d,key,i,table[tag]["continuous"])
                            for i,tag in enumerate(("development","confirmation"))})

def scale(v):
    if isinstance(v,(float,np.floating)):return round(float(v),9)
    if isinstance(v,dict):return {k:scale(x) for k,x in v.items()}
    if isinstance(v,list):return [scale(x) for x in v]
    return v

def save_json(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False)+"\n")

def equal(x,y):
    if isinstance(x,dict):return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
    if isinstance(x,list):return len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y))
    if isinstance(x,float):return abs(x-y)<1.e-7
    return x==y

def main():
    from diagnose import verify_numeric
    assert sys.argv[1:] in (["build"],["replay"])
    priv=sys.argv[1]=="build"
    p=HERE/"recorded"
    d,key=data(priv)
    if priv:
        src=DIR.parent/"phase113"
        raw=dict(np.load(src/"numeric.npz",allow_pickle=False))
        y=np.array(json.loads((DIR/"labels.json").read_text())["y"])
        ref=verify_numeric(d,raw,y)
        assert ref.shape==(G*R,12)
        p.mkdir(exist_ok=True)
        # Only numeric scores, pseudo-indices, weak receipts and post-run statistics.
        np.savez_compressed(p/"routing.npz",**{k:d[k] for k in ("support","mask","ids","aff")})
        np.savez_compressed(p/"numeric.npz",**raw)
        np.save(p/"audit_reference.npy",ref)
        save_json(p/"observer.json",key)
        save_json(p/"counts.json",json.loads((DIR/"counts.json").read_text()))
        for srcfile,dst in [(DIR/"complete.json","inference.json"),(src/"complete.json","fit.json")]:
            save_json(p/dst,json.loads(srcfile.read_text()))
    else:
        ref=np.load(p/"audit_reference.npy",allow_pickle=False)
    obs={}
    for i in range(2):
        for m in (False,True):
            obs[i,m]=run(d,key["tests"][i],key,i,m)
    table=analyze(obs)
    rows=list(expand(table))
    audit_table(d,key,table,ref)
    if priv:
        print_main({k:table[k] for k in ["development","confirmation"]})
        with (HERE/"curves.csv").open("w",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(["split","arrival","prior_subjects","feedback","arm","accuracy_pct","route_to_current_pct"])
            writer.writerows(rows)
        save_json(p/"summary.json",scale(table))
        print("exported",len(rows))
    else:
        saved=json.loads((p/"summary.json").read_text())
        for name in table:
            assert equal(saved[name],table[name]),name
        with (HERE/"curves.csv").open() as f:
            values=list(csv.reader(f))[1:]
            assert values==[list(map(str,r)) for r in rows]
        print("Replayed",len(rows),"curve entries, all intervals and diagnostic aggregates.")

if __name__=="__main__":main()
