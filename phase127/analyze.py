"""Numerical replay of a fixed 2 by 2 training-information intervention."""
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE/"recorded"
sys.path.insert(0,str(HERE.parent/"phase125"))
import report as ref

MODES = ("N","S","F","G")
METHODS = ref.METHODS
# Contrasts take the left minus the right. The interaction is an additive difference of differences.
PAIRS = (("G","N"),("S","N"),("F","N"),("G","F"),("G","S"))
SHORT = ("joint","immediate","retention","plasticity","random","skip","all")


def load(c,mode):
    path = ref.P/f"group{c}.npz" if mode=="N" else PUBLIC/f"{mode}{c}.npz"
    with np.load(path,allow_pickle=False) as f:
        z = {k:f[k] for k in f.files}
    ref.verify(z,c)
    return z


def summarize(delta, full=False):
    # Align paired evaluation examples across all 64 reuses before bootstrapping.
    by_task = delta.mean(axis=1)
    result = dict(ci=ref.interval(by_task))
    if full:
        result.update(by_task=by_task.tolist(), within=ref.dialogue_interval(delta),
                      positive_tasks=int((by_task>0).sum()),negative_tasks=int((by_task<0).sum()),
                      without_task=((by_task.sum()-by_task)/7).tolist())
    return result


def align(z, endpoint):
    y,p,o = z["final"],z["post"],z["order"]
    if endpoint=="final":
        raw,positions=y,list(range(8))
    elif endpoint=="retained":
        raw,positions=y[:,:,:7].astype(float)-p[:,:,:7],list(range(7))
    elif endpoint=="unseen":
        raw,positions=z["stopped"],[6,7]
    else:
        raise ValueError(endpoint)
    a=ref.alignment(raw,o,positions)
    assert np.allclose(a.mean((0,2)),100*raw.mean((0,2,3)))
    return {k:a[:,ids].mean(1) for k,ids in METHODS.items()}


def factorial(values, full=False):
    differences = {a+b:values[a]-values[b] for a,b in PAIRS}
    differences["interaction"] = differences["GF"]-differences["SN"]
    assert np.allclose(differences["interaction"],differences["GS"]-differences["FN"])
    assert np.allclose(differences["GN"],differences["GF"]+differences["FN"])
    return {k:summarize(v,full) for k,v in differences.items()}


def endpoint(raw, name):
    a={m:align(z,name) for m,z in raw.items()}
    estimates={m:{k:ref.interval(v.mean(1)) for k,v in w.items()} for m,w in a.items()}
    contrasts={m:{k:summarize(w["joint"]-v, name=="final" and k in SHORT)
                  for k,v in w.items() if k!="joint"} for m,w in a.items()}
    effects={k:factorial({m:w[k] for m,w in a.items()},name=="final" and k in SHORT)
             for k in METHODS}
    changes={k:factorial({m:w["joint"]-w[k] for m,w in a.items()},name=="final")
             for k in ("random","immediate","retention","plasticity")}
    for k in ("random","skip","all"):
        assert all(np.array_equal(a[m][k],a[n][k]) for m,n in (("S","N"),("G","F")))
    return dict(values=estimates,effects=effects,joint_minus=contrasts,relative_effects=changes)


def localization(z):
    # This diagnostic contrasts R's chosen candidates with uniform single-candidate expectation.
    x=z["at_end"].astype(float)
    y=(x[:,:,1:25]-x[:,:,:1])*(100./z["final"].shape[-1])
    mask=ref.pick(ref.independent_scores(z,0)["retention"])
    d=(y*mask[:,:,:,None]).sum(2)/6 - y.mean(2)
    own=np.stack([d[:,s,s] for s in range(5)],axis=1)
    others=(d.sum(2)-own)/7
    return {k:ref.blocked(v,z["order"][:,:5]) for k,v in (("source",own),("other",others))}


def compare(a,b):
    # Correctness flips include repeated exposures, not independent held-out examples.
    x,y = a["final"][:,0], b["final"][:,0]
    diff = (x.astype(float)-y).mean((1,2))*100
    overlap=(a["masks"][:,0]&b["masks"][:,0]).sum(-1)
    return dict(fixed=float((x&~y).mean()*100),lost=float((~x&y).mean()*100),
                ring=diff.reshape(4,16).mean(1).tolist(),
                orders=[int((diff>0).sum()), int((diff==0).sum()), int((diff<0).sum())],
                common_candidates=float(overlap.mean()),common_first=float(overlap[:,0].mean()))


def analyze(c):
    data = {m:load(c,m) for m in MODES}
    for a,b in (("G","F"),("S","N")):
        for key in ("masks","post","final","stopped"):
            assert np.array_equal(data[a][key][:,7:],data[b][key][:,7:])
    out={k:endpoint(data,k) for k in ("final","retained","unseen")}
    out["attribution"] = {m:ref.attribution(z) for m,z in data.items()}
    out["localization"] = {m:localization(z) for m,z in data.items()}
    out["movements"] = {a+b:compare(data[a],data[b]) for a,b in PAIRS}
    for k,v in out["movements"].items():
        assert np.isclose(v["fixed"]-v["lost"],out["final"]["effects"]["joint"][k]["ci"][0])
    return out


def decision(groups):
    primary=groups[:2]
    def effect(key):
        return [g["final"]["effects"]["joint"][key]["ci"] for g in primary]
    def stable(arr):
        return all(v[1]>0 for v in arr)
    return dict(full_higher=stable(effect("GN")),
                joint_information={k:stable(effect(k)) for k in ("SN","FN","GF","GS")},
                full_vs_controls={k:stable([g["final"]["joint_minus"]["G"][k]["ci"] for g in primary])
                                  for k in ("immediate","random","retention")},
                relative_gain={k:stable([g["final"]["relative_effects"][k]["GN"]["ci"] for g in primary])
                               for k in ("immediate","random")})


def main():
    groups = [analyze(c) for c in range(4)]
    for i,g in enumerate(groups):
        values=g["final"]["values"]
        print(i, {m:round(values[m]["joint"][0],3) for m in MODES},
              "full - original",np.round(g["final"]["effects"]["joint"]["GN"]["ci"],3))
    outcome=decision(groups)
    print(outcome)
    (PUBLIC/"summary.json").write_text(json.dumps(dict(groups=groups,decision=outcome),
                                      ensure_ascii=False,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
