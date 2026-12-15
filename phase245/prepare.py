"""Read the three v4 inputs only. The label files stay with the local scorer."""
from pathlib import Path
from collections import Counter, defaultdict
import json,random,re,zipfile,urllib.request
from itertools import combinations
from difflib import SequenceMatcher

R=Path("runs/phase245")
SRC="bfcl_eval/eval_checker/multi_turn_eval/"
SETS=("miss_param","base","miss_func")
CLS=("GorillaFileSystem","TradingBot","TravelAPI","VehicleControlAPI")
def load(parent,k):
    return [json.loads(l) for l in (parent/("BFCL_v4_multi_turn_"+k+".json")).read_text().splitlines() if l.strip()]

def obtain():
    R.mkdir(parents=True,exist_ok=True,mode=0o700)
    wheel=R/"upstream.whl"
    if not wheel.exists():
        with urllib.request.urlopen("https://pypi.org/pypi/bfcl-eval/2026.3.23/json",timeout=30) as r:
            url=next(x["url"] for x in json.load(r)["urls"] if x["filename"].endswith(".whl"))
        with urllib.request.urlopen(url,timeout=90) as r:
            wheel.write_bytes(r.read())
    pkg=R/"pkg"
    # Only the eight local simulator classes, no web, memory or external APIs.
    with zipfile.ZipFile(wheel) as z:
        for file in z.namelist():
            if not file.startswith("bfcl_eval/") or ".." in Path(file).parts:continue
            if (file.startswith(SRC) and file.endswith(".py") and "memory_" not in file and "web_search" not in file) or file.endswith("/executable_backend_config.py") or file.startswith("bfcl_eval/data/multi_turn_func_doc/") or file.endswith(tuple("_multi_turn_"+k+".json" for k in SETS)):
                if not (pkg/file).exists():z.extract(file,pkg)
    return pkg/"bfcl_eval/data"

def norm(s):
    return " ".join(re.findall(r"\w+",s.lower()))
def utterances(e):
    return [norm(t["content"])for q in e["question"] for t in q if t["role"]=="user"]
def group(data):
    D={k:{int(e["id"].rsplit("_",1)[-1]):e for e in load(data,k)} for k in SETS}
    assert all(sorted(g)==list(range(200)) for g in D.values())
    # Group all variants of a scenario together. Do not inspect solution files.
    B=D["base"]
    assert all(d[i]["path"]==B[i]["path"] for d in D.values() for i in B)
    paths={i:json.dumps(e["path"],sort_keys=True) for i,e in B.items()}
    freq=Counter(paths.values())
    eligible=[i for i in B if freq[paths[i]]==1]
    def domain(i):
        return next(c for c in CLS if c in B[i]["involved_classes"])
    rank=list(sorted(eligible));random.Random(3201).shuffle(rank)
    turns={i:set(t for d in D.values() for t in utterances(d[i]) if len(t.split())>=12) for i in rank}
    query={i:" ".join(utterances(B[i])) for i in rank}
    clean=[]; dropped=[]
    for i in rank:
        for j in clean:
            if turns[i]&turns[j] or query[i]==query[j]:
                dropped.append((i,j,"duplicate")); break
            if domain(i)!=domain(j):continue
            a,b=query[i],query[j]
            if min(len(a),len(b))<.86*max(len(a),len(b)):continue
            m=SequenceMatcher(a=a,b=b,autojunk=False)
            if m.quick_ratio()>=.92 and m.ratio()>=.92:
                dropped.append((i,j,"near"));break
        else:clean.append(i)
    return D,domain,clean,dropped

if __name__=="__main__":
    data=obtain()
    D,domain,clean,dropped=group(data)
    print(len(clean),Counter(domain(i) for i in clean),Counter(p[-1]for p in dropped))

def partition():
    data=obtain(); D,domain,candidates,dropped=group(data)
    assert len(candidates)>=190
    part=defaultdict(list)
    for j,dom in enumerate(CLS):
        row=[i for i in candidates if domain(i)==dom]
        for key,n in (("pilot",2),("check",2),("first",12+j%2),("second",12+j%2),
                      ("paired",12+int(j>=2))):
            part[key].extend(row[:n]);row=row[n:]
        part["novel"].extend(row)
    rng=random.Random(721104)
    for v in part.values():rng.shuffle(v)
    assert sorted(sum(part.values(),[]))==sorted(candidates)
    assert [len(part[k]) for k in ("first","second","paired")]==[50]*3
    aliases={};private={};counter=iter(rng.sample(range(100001,999999),500))
    spec=dict(pilot=[0,1],check=[0,1,2],first=[0],second=[1],paired=[0,1],novel=[2])
    for key,indices in part.items():
        aliases[key]=[]
        for kind in spec[key]:
            aliases[key].append([])
            for i in indices:
                code=str(next(counter));aliases[key][-1].append(code)
                private[code]=[SETS[kind],i]
    (R/"private.json").write_text(json.dumps(dict(split=part,aliases=aliases,private=private)))
    def inputs(ids,filename):
        out={}
        for code in ids:
            kind,i=private[code];e=D[kind][i]
            # Future tools and user messages are owned by the simulator. No path,
            # type, answer, reward, or reference action enters a policy prompt.
            out[code]={k:v for k,v in e.items() if k in (
                "initial_config","question","involved_classes","missed_function","excluded_function")}
        (R/filename).write_text(json.dumps(out,sort_keys=False))
    for keys,name in ((("pilot","check"),"development"),(("first","second"),"learn"),(("paired","novel"),"hold")):
        ids=[i for key in keys for x in aliases[key] for i in x]
        rng.shuffle(ids);inputs(ids,name+".json")
        (R/(name+"_order.json")).write_text(json.dumps([x for k in keys for x in aliases[k]]))
    return part
