"""Score sealed early-service predictions and record retrospective context counts."""
from collections import defaultdict,Counter
import json
import numpy as np
from local_score import PUB,OUT,read,paired_errors,answers,natural,job,get
from split import relations,read as source,key,read_local
from select_rows import normalize

WIDTHS=(4,28,12,26,14,14,35,5,38,1)


def context():
    # Post-hoc descriptive overlap only. Matching text is neither necessary
    # nor sufficient evidence of implicit transfer.
    data=read(OUT,"inputs")
    groups=defaultdict(list)
    for t,task in enumerate(read(OUT,"local_ids")):
        for d,(i,j,s,first) in enumerate(task):
            groups[i].append((j,s,first,t,d))
    count=Counter()
    for i,v in groups.items():
        docs=source(f"dialogues_{i:03d}")
        for j,s,first,t,d in v:
            turns=docs[j]["turns"]
            spec=data["exam"][str(s)]
            earlier={normalize(value) for u in turns[:first:2] for f in u["frames"]
                     if f["service"]!=spec["service"] for values in f["state"]["slot_values"].values()
                     for value in values if normalize(value) not in ("","dontcare")}
            user=data["cases"][t][d]["turns"][0]
            visible=" "+normalize(" ".join(user))+" "
            now=next(f for f in turns[first]["frames"] if f["service"]==spec["service"])
            all_fields=now["state"]["slot_values"]
            found=[normalize(value) for name,_ in spec["fields"] for value in all_fields.get(name,[])
                   if normalize(value) in earlier]
            count["shared_first"]+=int(bool(found))
            count["shared_not_literal"]+=int(any((" "+v+" ") not in visible for v in found))
    return dict(count)


def main():
    folder=OUT/"149"
    assert (folder/"exit1").read_text().strip()=="0"
    closed=read(folder,"closed")
    assert job(148)["sealed"]<float((folder/"run1.log").read_text().split()[1])<closed["sealed"]
    inputs=read(OUT/"first","inputs")
    cases=inputs["fresh"]
    ix=read(OUT/"first","local_ids")
    blocked={(i,j) for n,kind in [(131,"train_ids")]+[(n,"local_ids") for n in (131,134,137,140,143,146)]
             for task in read_local(n,kind) for i,j,*_ in task}
    ids={(i,j) for task in ix for i,j,*_ in task}
    assert len(ids)==177 and not ids.intersection(blocked)
    assert len({key(v) for task in cases for v in task})==177
    pairs=[relations(inputs["specs"][b[0]["spec"]]) for b in cases]
    z=get(folder/"index.npz")["rows"]
    expected=[[-1,t,j,u,k,b["spec"],-1] for t,task in enumerate(cases) for j,b in enumerate(task)
              for u in range(len(b["turns"])) for k in range(len(inputs["specs"][b["spec"]]["fields"]))]
    assert np.array_equal(z,expected)
    assert closed["predictions"]==len(z)*64*2*11
    labels,info=answers(OUT/"first","fresh",WIDTHS,1,0)
    movements=[]
    for c in (0,1):
        raw=np.unpackbits(get(folder/f"out{c}.npz")["first"],axis=-1,count=len(z),bitorder="little").astype(bool)
        assert raw.shape==(64,11,len(z))
        scored=natural(raw,labels[0],WIDTHS)
        e,changes=paired_errors(raw,labels[0],pairs)
        movements.append(changes)
        np.savez_compressed(PUB/f"extra{c}.npz",first=scored,first_errors=e)
    data=dict(scan=info,overlap=0,predictions=closed["predictions"],context=context(),role_changes=movements)
    (PUB/"supplement.json").write_text(json.dumps(data,indent=2)+"\n")
    print(info,data["context"])


if __name__=="__main__":
    main()
