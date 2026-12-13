"""Fresh unused examples, using exactly the old split's ordering and filter. No answer column."""
import sys
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT/"runs"/"phase114"
sys.path.insert(0,str(ROOT/"phase112"))
# The name prepare is also used locally. Load the frozen filter by path.
import importlib.util
spec=importlib.util.spec_from_file_location("filter112",ROOT/"phase112"/"prepare.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
from design import DIR
import pyarrow.parquet as pq


def make(follow_up=False):
    seen=old.Unique()
    prior={old.fold(row[0]) for row in json.loads((DIR/"inputs.json").read_text())["q"]}
    assert len(prior)==5120
    q,local,extra=[],[],[]
    entry=[]
    for part,initial,size in (("validation",64,48),("train",1216,1408)):
        pool=[[] for _ in old.SUBJECTS]
        table=pq.read_table(DIR/(part+".parquet"),columns=old.COLS+["subject_name","choice_type"])
        for i,d in enumerate(table.to_pylist()):
            if d["choice_type"]!="single" or d["subject_name"] not in old.SUBJECTS:continue
            row=[" ".join((d[f] or "").split()) for f in old.COLS]
            if not old.valid(row) or not seen.accept(row[0]):continue
            pool[old.SUBJECTS.index(d["subject_name"])].append((i,row))
        for j,rows in enumerate(pool):
            skip,count=initial,size
            idx=old.shuffle(len(rows),112307+1000*j+skip)
            assert len(idx)>=skip+count
            assert all(old.fold(rows[t][1][0]) in prior for t in idx[:skip])
            if follow_up:
                if part=="validation":continue
                skip += count
                count=512
                assert len(idx)>=skip+count
            sub=[]
            for off,t in enumerate(idx[skip:skip+count]):
                raw,row=rows[t]
                assert old.fold(row[0]) not in prior
                if part=="train" and off<1024 and off%128>=80:extra.append(len(q))
                sub.append(len(q))
                local.append([part,raw])
                q.append(row)
            entry.append(sub)
    if follow_up:
        original=json.loads((OUT/"exam.json").read_text())
        stems={old.fold(row[0]) for row in original["q"]}
        assert len(q)==2048 and all(old.fold(row[0]) not in stems for row in q)
        repeat=[original["q"][i] for i in original["extra"]]
        assert len(repeat)==1536
        (OUT/"repeat.json").write_text(json.dumps(dict(q=q,repeat=repeat),separators=(",",":")))
        (OUT/"repeat_ids.json").write_text(json.dumps(local))
        print("new",len(q),"probes",len(repeat))
        return
    assert len(q)==5824 and len(set(extra))==1536 and len(entry)==8
    (OUT/"exam.json").write_text(json.dumps(dict(q=q,extra=extra),separators=(",",":")))
    (OUT/"exam_ids.json").write_text(json.dumps(local))
    print(len(q),len(extra))


if __name__=="__main__":
    make(sys.argv[1:]==["repeat"])
