"""Re-use anonymized development decisions. Reference labels are never an online gate."""
from pathlib import Path
from collections import defaultdict,Counter
from itertools import combinations
import sys
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"phase58"))
from catalog import plans,canonical


def nearby():
    src=json.loads((ROOT/"runs"/"phase58"/"inputs.json").read_text())
    index=defaultdict(list)
    lengths=[]
    for block in src["train"]:
        for r in block:
            bag=set(canonical(r["text"]).split())
            for term in bag:
                index[term].append(len(lengths))
            lengths.append(len(bag))
    out=[]
    for i,x in enumerate(src["test"]):
        terms=set(canonical(x).split())
        overlap=Counter(j for word in terms for j in index[word])
        if any(5*h>=4*(len(terms)+lengths[j]-h) for j,h in overlap.items()):
            out.append(i)
    return out


def compare(near):
    chosen=dict(frozen=(58,"frozen"),vote=(58,"vote"),immediate=(59,"immediate"),
                full=(60,"full"),expert=(62,"gain"),nonlinear=(62,"nonlinear"))
    raw={n:list(map(json.loads,(ROOT/f"phase{n}"/"recorded/decisions.jsonl").read_text().splitlines()))
         for n in range(58,63)}
    end={n:rows[9048:] for n,rows in raw.items()}
    assert all(len(rows)==924 for rows in end.values())
    for n,rows in raw.items():
        assert all((r["index"],r["step"],r["target"])==(q["index"],q["step"],q["target"])
                   for q,r in zip(raw[58],rows,strict=True))
    alignment={}
    for k in ("frozen","vote"):
        alignment[k]={str(n):sum(row[k]!=comp[k] for row,comp in zip(end[58],rows,strict=True))
                      for n,rows in end.items()}
    alignment["immediate"]=dict(repeat=sum(z["immediate"]!=q["immediate"] for z,q in zip(end[59],end[61],strict=True)),
                                 shared=sum(z["immediate"]!=q["shared"] for z,q in zip(end[59],end[62],strict=True)))
    old,new=plans(580)[-2:]
    all_rows=[]
    for i,r in enumerate(end[58]):
        y=r["target"]
        peers=sum(raw[58][j]["target"]==y for j in r["neighbours"])
        pred={k:end[n][i][key] for k,(n,key) in chosen.items()}
        fine={k:p==y for k,p in pred.items()}
        joint={k:(old[y],new[y])==(old[p],new[p]) for k,p in pred.items()}
        all_rows.append(dict(fine=fine,joint=joint,nearby=i in near,peers=peers))
    def scores(rows):
        return dict(n=len(rows),**{a:{k:sum(r[a][k] for r in rows) for k in chosen} for a in ("joint","fine")})
    groups=dict(near=scores([r for r in all_rows if r["nearby"]]),
                remaining=scores([r for r in all_rows if not r["nearby"]]))
    for a,b in ((0,0),(1,3),(4,7),(8,8)):
        groups[f"{a}..{b}"]=scores([r for r in all_rows if a<=r["peers"]<=b])
    limits={}
    for a,b in combinations(["vote","full","nonlinear"],2):
        limits[a+"+"+b]={}
        for key in ("fine","joint"):
            counts=Counter(str(int(r[key][a]))+str(int(r[key][b])) for r in all_rows)
            limits[a+"+"+b][key]=dict(sorted(counts.items()))
    return dict(alignment=alignment,groups=groups,complement=limits,near=near)


if __name__=="__main__":
    path=HERE/"intents.json"
    if sys.argv[1:]==["replay"]:
        expected=json.loads(path.read_text())
        out=compare(expected["near"])
        assert out==expected
    else:
        assert len(sys.argv)==1
        out=compare(nearby())
        path.write_text(json.dumps(out,indent=2)+"\n")
    print(out["alignment"])
    for k,g in out["groups"].items():
        print(k,g["n"],list(g["fine"].values()),list(g["joint"].values()))
    print(out["complement"])
