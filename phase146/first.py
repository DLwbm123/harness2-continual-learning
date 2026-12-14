"""Prepare the post-hoc first-service check based only on visible inputs."""
from collections import defaultdict
from split import OUT,load,read,key,schema,read_local
from select_rows import visible
import json


def main():
    assert (OUT/"148"/"exit1").read_text().strip()=="0"
    pool=load(71)
    specs,lookup=schema(read("schema"))
    assert specs==pool["specs"]
    ids=sorted(int(i) for i in read_local(146,"inputs")["exam"])
    source={(v["spec"],key(v)):v for v in pool["dev"] if v["spec"] in ids}
    assert len(source)==178
    blocked={(i,j) for n,kind in [(131,"train_ids")]+[(n,"local_ids") for n in (131,134,137,140,143,146)]
             for task in read_local(n,kind) for i,j,*_ in task}
    used=set()
    match={}
    for i in range(1,128):
        for j,doc in enumerate(read(f"dialogues_{i:03d}")):
            v=visible(doc,specs,lookup)
            if v is None:
                continue
            if (i,j) in blocked:
                used.add(key(v))
            ix=v["spec"],key(v)
            if ix in source and source[ix]==v:
                match.setdefault(ix,[i,j,ix[0],len(v["turns"])])
    groups=defaultdict(list)
    for ix,v in source.items():
        if key(v) in used:
            continue
        assert tuple(match[ix][:2]) not in blocked
        groups[ix[0]].append((match[ix],v))
    cases=[[v for _,v in groups[k]] for k in ids]
    locs=[[idx for idx,_ in groups[k]] for k in ids]
    assert [len(b) for b in cases]==[4,28,12,26,14,14,35,5,38,1]
    path=OUT/"first"
    path.mkdir(exist_ok=True)
    for name,item in (("inputs",dict(specs=specs,fresh=cases)),("local_ids",locs)):
        (path/(name+".json")).write_text(json.dumps(item,separators=(",",":"))+"\n")
    print([len(b) for b in cases])


if __name__=="__main__":
    main()
