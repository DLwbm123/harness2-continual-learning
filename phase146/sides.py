"""Post-hoc paired-side diagnostic. Reuse the exact sealed answers without re-fitting."""
import json
import numpy as np
from config import NAMES
from validate import get,OUT,PUB
from local_score import read_second,answers,read,relations
from supp_score import WIDTHS


def side_scores(raw,truth,pairs,reference):
    by_type=np.zeros((2,len(NAMES),6),dtype=np.int64)
    fields=np.zeros((len(NAMES),2,2),dtype=np.int64)
    start=0
    for t,task in enumerate(truth):
        # The preselected first five operations have cities, the last five have
        # dates. The fifth operation also has a second, date pair.
        for y in task:
            stop=start+y.size
            p=np.maximum.accumulate(raw[...,start:stop].reshape(64,len(NAMES),*y.shape),axis=2)
            for index,(a,b) in enumerate(pairs[t]):
                kind=int(t>=5 or index==1)
                for yes,no in ((a,b),(b,a)):
                    ix=y[:,yes]&~y[:,no]
                    if not ix.any():
                        continue
                    pos=p[:,:,ix,yes]
                    neg=p[:,:,ix,no]
                    hit=(pos&~neg)
                    measures=(neg,~pos,hit,~pos&neg,pos|neg,pos&neg)
                    for m,mask in enumerate(measures):
                        by_type[kind,:,m]+=mask.sum((0,2))
            failures=np.any(p!=y,axis=(2,3))
            for i in (6,10):
                flips=failures[:,0]!=failures[:,i]
                which=sorted({f for pair in pairs[t] for f in pair})
                on_pair=np.any(p[:,i][:,:,which]!=p[:,0][:,:,which],axis=(1,2))
                for k in range(2):
                    for win in range(2):
                        fields[i,k,win]+=np.sum(flips&(on_pair==k)&(failures[:,0]==win))
            start=stop
    assert start==raw.shape[-1]
    all_hits=by_type.sum(0)
    assert np.array_equal(all_hits[:,:2],reference.sum(1)[:,:2])
    assert np.array_equal(all_hits[:,2],all_hits[:,4]-all_hits[:,0])
    sizes=by_type[:,:,4]+by_type[:,:,1]-by_type[:,:,3]
    assert (sizes==sizes[:,:1]).all() and np.array_equal(sizes.sum(0),reference.sum(1)[:,2])
    out={}
    for i,name in enumerate(NAMES):
        record={}
        for label,m,n in (("place",by_type[0,i],sizes[0,i]),("date",by_type[1,i],sizes[1,i]),
                          ("all",all_hits[i],sizes[:,i].sum())):
            record[label]=dict(n=int(n),early=int(m[0]),miss=int(m[1]),both_correct=int(m[2]),
                              reversed=int(m[3]),joint_rate=float(100*m[2]/n))
        if i in (6,10):
            record.update(changes_without_pair=fields[i,0].tolist(),changes_with_pair=fields[i,1].tolist())
        out[name]=record
    return out


def main():
    assert (PUB/"summary.json").exists()
    labels,_,pairs=read_second(read(OUT,"inputs"))
    src=read(OUT/"first","inputs")
    p1=[relations(src["specs"][b[0]["spec"]]) for b in src["fresh"]]
    y1,_=answers(OUT/"first","fresh",WIDTHS,1,0)
    out={}
    for label,truth,roles,jobs,file,col in (
         ("second",labels[0],pairs,(147,148),"group","errors"),
         ("first",y1[0],p1,(149,),"extra","first_errors")):
        n=sum(y.size for b in truth for y in b)
        arrays=[]
        reference=[]
        for c in (0,1):
            encoded=np.concatenate([get(OUT/str(job)/f"out{c}.npz",[label])[label] for job in jobs],axis=1)
            arrays.append(np.unpackbits(encoded,axis=-1,count=n,bitorder="little").astype(bool))
            reference.append(get(PUB/f"{file}{c}.npz",[col])[col])
        out[label]=[side_scores(a,truth,roles,b) for a,b in zip(arrays,reference)]
    (PUB/"sides.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
