"""Run only on the observer. Never export the label file or raw exam items."""
from design import *
import pyarrow as pa
import pyarrow.parquet as pq
import collections
import unicodedata
import re
import json

COLS=["question","opa","opb","opc","opd"]
def fold(s):
    return " ".join(re.findall(r"[\w]+",unicodedata.normalize("NFKC",s).casefold()))
def valid(q):
    stem,*a=q
    if len(fold(stem).split())<4 or len(set(map(fold,a)))!=4 or not all(map(fold,a)):
        return False
    if sum(len(x.encode()) for x in q)>530 or any("<|" in x for x in q):
        return False
    if re.search(r"(?i)\b(?:image|picture|shown|depicted|figure|arrow|diagram|photograph|radiograph shown|fig\.|illustration|labelled)\b|https?://",stem):
        return False
    invalid=r"(?i)(\b(?:both|neither|all|none|either)\b.{0,25}\b(?:above|these|options|below|of the|[abcd])\b|\b[abcd]\s*(?:\+|&|and|or|,)\s*[abcd]\b|\b(?:option|choice|statement)\s*[\(\[]?[abcd]\b|^(all|none|both|neither|all are correct|all are true|all are false|all of them|none of them|[abcd])[\W_]*$)"
    return not any(re.search(invalid,x) for x in a) and not re.search(r"(?i)\b(?:options?|choices?)\s*[\(\[]?[a-d]\b",stem)

class Unique:
    """Exact stem, or character four-gram Jaccard at least 0.8. Exact prefix filter."""
    def __init__(self):
        self.keys=set()
        self.grams=[]
        self.index=collections.defaultdict(list)
    def accept(self,text):
        s=fold(text)
        if s in self.keys:return False
        g={s[j:j+4] for j in range(len(s)-3)}
        pref=sorted(g)[:len(g)-(4*len(g)+4)//5+1]
        prev={i for a in pref for i in self.index.get(a,())}
        for i in prev:
            h=self.grams[i]
            if min(len(g),len(h))*5<4*max(len(g),len(h)):continue
            common=len(g&h)
            if common*9>=4*(len(g)+len(h)):return False
        self.keys.add(s)
        for a in pref:self.index[a].append(len(self.grams))
        self.grams.append(g)
        return True

def read(part):
    p=DIR/(part+".parquet")
    pf=pq.ParquetFile(p)
    info=json.loads(pf.schema_arrow.metadata[b'huggingface'])
    assert info["info"]["features"]["cop"]["names"]==list("abcd")
    data=pq.read_table(p,columns=COLS+["cop","subject_name"],
                 filters=[("subject_name","in",list(SUBJECTS)),("choice_type","=","single")])
    return data.to_pylist()

def dump(name,obj):
    (DIR/(name+".json")).write_text(json.dumps(obj,separators=(",",":"))+"\n")

def main():
    seen=Unique()
    rows,truth,roles=[],[],[]
    attr={}
    for split in ("validation","train"):
        groups=[[] for _ in SUBJECTS]
        data=read(split)
        counts=[collections.Counter() for _ in SUBJECTS]
        for d in data:
            j=SUBJECTS.index(d["subject_name"])
            count=counts[j]
            count["single"]+=1
            x=[" ".join((d[f] or "").split()) for f in COLS]
            if not valid(x):continue
            count["eligible"]+=1
            if not seen.accept(x[0]):continue
            count["unique"]+=1
            assert d["cop"] in range(4)
            groups[j].append((x,d["cop"]))
        for j,g in enumerate(groups):
            cap=HOLD if split=="validation" else DEV+N*R
            print(split,SUBJECTS[j],dict(counts[j]),"take",cap,flush=True)
            assert len(g)>=cap
            for rank,i in enumerate(shuffle(len(g),112307+1000*j+cap)[:cap]):
                x,y=g[i]
                # Keep native order for the unmodified solver. Identity stays local to a question.
                rows.append(x)
                truth.append(y)
                roles.append([j,(-2 if split=="validation" else -1 if rank<DEV else (rank-DEV)//N)])
        attr[split]=counts
    m=len(rows)
    order=shuffle(m,112350)
    index={old:new for new,old in enumerate(order)}
    def ids(j,r):
        return [index[i] for i,v in enumerate(roles) if v==[j,r]]
    tests=[]
    for r in [-1,-2]:
        gg=[ids(j,r) for j in range(G)]
        seqs=[]
        for rep in range(R):
            rng=random.Random(112401+rep*5+r)
            chunks=[x.copy() for x in gg]
            for c in chunks:rng.shuffle(c)
            rng.shuffle(chunks)
            long=sum(chunks,[])
            short=[c[i:i+32] for c in chunks for i in range(0,len(c),32)]
            rng.shuffle(short)
            mixed=long.copy()
            rng.shuffle(mixed)
            seqs.append([long,mixed,sum(short,[])])
        tests.append(dict(ids=sorted(sum(gg,[])),orders=seqs))
    rng=random.Random(112603)
    streams=[]
    extra=[]
    for r in range(R):
        tasks=[]
        for j in range(G):
            ix=ids(j,r)
            assert len(ix)==N
            extra.extend(ix[t] for t in ANCHORS)
            receipts=[]
            for i in ix:
                y=truth[order[i]]
                tmp=list(range(4))
                rng.shuffle(tmp)
                v=tmp.index(y)//2
                receipts.append([int(tmp.index(k)//2==v) for k in range(4)])
            tasks.append(dict(ix=ix,mask=receipts))
        streams.append(tasks)
    assert len(set(extra))==R*G*24 and len(rows)==G*(R*N+DEV+HOLD)
    dump("inputs",dict(q=[rows[i] for i in order],extra=sorted(extra)))
    dump("schedule",dict(streams=streams,tests=tests))
    dump("labels",dict(y=[truth[i] for i in order],role=[roles[i] for i in order]))
    dump("counts",attr)

if __name__=="__main__":main()
