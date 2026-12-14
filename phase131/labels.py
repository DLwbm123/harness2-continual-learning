"""Local-only label materialization in two strictly ordered stages."""
from collections import Counter,defaultdict
import json
import time
import numpy as np
from seal import OUT,sealed
from select_rows import read

def answers(training):
    name="train_ids" if training else "local_ids"
    per_task=([24]*8 if training else [32,32,32,32,32,24,24,16])*2
    locs=json.loads((OUT/f"{name}.json").read_text())
    d=json.loads((OUT/"inputs.json").read_text())
    pending=defaultdict(list)
    ref=[[None]*n for n in per_task]
    counts=Counter()
    assert len(locs)==16
    for task,rows in enumerate(locs):
        assert len(rows)==per_task[task]
        for idx,(i,j,spec,n) in enumerate(rows):
            pending[i].append((task,idx,j,spec,n))
    for i,entries in pending.items():
        docs=read(f"dialogues_{i:03d}")
        for task,idx,j,spec,n in entries:
            bundle=d["specs"][spec]
            case=d["groups"][task//8][task%8][idx+(0 if training else 24)]
            assert case["spec"]==spec and len(case["turns"])==n
            actual=[]
            for step,turn in enumerate(docs[j]["turns"][:2*n:2]):
                assert turn["utterance"][:700]==case["turns"][step][1]
                frames=[f for f in turn["frames"] if f["service"]==bundle["service"]]
                assert len(frames)<=1
                values=frames[0]["state"]["slot_values"] if frames else {}
                actual.append([bool(values.get(k)) for k,_ in bundle["fields"]])
                counts["absent_frames"]+=int(not frames)
            y=np.array(actual,dtype=bool)
            assert y.shape==(n,len(bundle["fields"]))
            counts["dialogues"]+=1
            counts["terminal_mismatch"]+=int(not y[-1].all())
            counts["not_monotone"]+=int((y[:-1]&~y[1:]).any())
            ref[task][idx]=y
    return ref,locs,dict(counts)

def train_only():
    sealed()
    assert not (OUT/"events.npz").exists()
    start=time.time()
    ref,locs,audit=answers(True)
    rows,events=[],[]
    for t,task in enumerate(ref):
        for d,y in enumerate(task):
            previous=np.vstack((np.zeros_like(y[:1]),np.maximum.accumulate(y,axis=0)[:-1]))
            first=y&~previous
            for i,j in np.ndindex(y.shape):
                rows.append([t//8,t%8,d,i,j,locs[t][d][2]])
                events.append(first[i,j])
    audit.update(rows=len(rows),events=int(sum(events)),start=start)
    print(audit)
    np.savez(OUT/"events.npz",rows=np.asarray(rows,dtype=np.int32),events=np.array(events,dtype=bool))
    (OUT/"train_audit.json").write_text(json.dumps(audit)+"\n")

if __name__=="__main__":
    train_only()
