"""After completion, verify the label routing and raw predictions before scoring any holdout."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUN = ROOT / "runs" / HERE.name
PUBLIC = HERE / "recorded"
OLD = ROOT / "runs" / "phase125" / "126"
sys.path.insert(0,str(ROOT / "phase125"))
from observer import answers, score
from schedule import ARMS, orders, random_masks, values, top, previous, ESTIMATE, REFERENCE

MODES = ("S","F","G")
BITS = ("post","final","stopped","at_end","novel")


def load(folder,name):
    with np.load(folder/name,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def validate(row,c,j,order,pos):
    assert row["order"].tolist()==order
    assert row["old"].shape==(4,5,5,24) and row["change"].shape==(4,5,2,3,24)
    assert all(np.isfinite(v).all() for v in row.values())
    m = row["masks"]
    assert m.shape==(13,5,24) and (m[:11].sum(2)==6).all()
    assert not m[11].any() and m[12].all()
    assert np.array_equal(m[7:11].transpose(1,0,2),random_masks(c%2,j))
    for s in range(5):
        assert np.array_equal(m[6,s],top(row["local"][s]))
        for a,name in enumerate(ESTIMATE):
            v = values(row["old"][a,s,:s+1],row["change"][a,s])
            assert np.array_equal(m[a,s],top(v[name]))
        for a,name in enumerate(REFERENCE):
            assert np.array_equal(m[ARMS.index(name),s],previous(name,row["grid"][a,s]))
    for key in ("old","change","grid"):
        assert np.allclose(row[key][:,0],row[key][0,0],atol=1.e-12,rtol=0.)
    assert np.array_equal(row["bound"], np.cumsum([0]+[(pos[:,1]==k).sum() for k in order]))
    for key in BITS:
        count = len(pos)-row["bound"][{"novel":4,"stopped":6}.get(key,0)]
        assert row[key].shape[-1]==(count+7)//8
        row[key] = np.unpackbits(row[key],axis=-1,count=count,bitorder="little").astype(bool)
    assert (row["post"][:,:row["bound"][3]]==row["post"][0,:row["bound"][3]]).all()
    assert np.array_equal(row["final"][:,row["bound"][7]:],row["post"][:,row["bound"][7]:])
    assert (row["at_end"][:,25]==row["final"][0]).all()


def before_scoring():
    assert (RUN/"exit1").read_text().strip()=="0"
    meta = json.loads((RUN/"complete.json").read_text())
    manifest = {f"{m}{c}_{j:02}.npz" for c in range(4) for j in range(64) for m in MODES}
    assert len(meta["parts"])==len(manifest)==768 and set(meta["parts"])==manifest
    assert sorted(meta["sanity"])==[f"N{c}_00.npz" for c in range(4)]
    assert tuple(meta["arms"])==ARMS and meta["max_diff"]<1.e-8
    train = json.loads((RUN/"audit_train.json").read_text())
    signals = []
    sealed = []
    for c in range(4):
        pos = load(RUN,f"positions{c}.npz")["pos"]
        assert np.array_equal(pos,load(OLD,f"positions{c}.npz")["pos"])
        assert np.all(pos[:,0]==c%2) and pos[:,2].min()==48
        assert pos[:,2].max()==(79 if c<2 else 95)
        logs = {}
        for role in ("fit","probe"):
            stats = [s for s in meta["signals"][c//2] if s["group"]==c%2 and s["role"]==role]
            assert sorted(s["task"] for s in stats)==list(range(8))
            tot = {k:sum(s[k] for s in stats) for k in stats[0] if k not in ("task","role","group")}
            assert tot["rows"]==train[c][role]["observations"]
            logs[role] = tot
        signals.append(logs)
        groups = {m:[] for m in MODES}
        for j,order in enumerate(orders()):
            prior = load(OLD,f"p{c}_{j:02}.npz")
            if j==0:
                sanity = load(RUN,f"N{c}_00.npz")
                for key in ("masks","order","bound",*BITS):
                    assert np.array_equal(sanity[key],prior[key]), (c,key)
                for key in ("old","change","grid","local"):
                    assert np.allclose(sanity[key],prior[key],atol=1.e-10,rtol=0.),(c,key)
            rows = {m:load(RUN,f"{m}{c}_{j:02}.npz") for m in MODES}
            for a,b in ((prior,rows["S"]), (rows["F"],rows["G"])):
                for key in ("masks","post","final","stopped"):
                    assert np.array_equal(a[key][7:],b[key][7:]), (c,j,key)
            for m,z in rows.items():
                validate(z,c,j,order,pos)
                groups[m].append(z)
        sealed.append((pos,groups))
    print("Verified all predictions, fixed selections, task orders and four original replays.",flush=True)
    return sealed, dict(training=train,signals=signals,controls_match=True,unlabelled_replays=4,
                        supervised_streams=len(manifest),max_weight_difference=meta["max_diff"])


def main():
    sealed, audit = before_scoring()
    PUBLIC.mkdir(exist_ok=True)
    audit["evaluation"]=[]
    for pool,stage in enumerate((125,123)):
        truth,checks = answers(ROOT/"runs"/f"phase{stage}",[32,48][pool])
        audit["evaluation"].append(checks)
        for h in (0,1):
            c=2*pool+h
            pos,groups = sealed[c]
            for mode,group in groups.items():
                data = score(h,group,pos,truth)
                np.savez_compressed(PUBLIC/f"{mode}{c}.npz",**data)
            print("scored",c,flush=True)
    (PUBLIC/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")


if __name__=="__main__":
    main()
