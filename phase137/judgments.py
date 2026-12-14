"""Training-only audit after prediction lock. Publish only aggregate counts."""
from collections import defaultdict
import json
import numpy as np
from seal import OUT,P,HERE,sealed
from evaluate import SOURCE,answers,NEW,read

CHOICES=("all","veto","prefix","later","two_text","trial","gate","reverse","oracle")


def table(col,rows,unique):
    def totals(seq):
        n=np.zeros(4)
        for _,truth,v in seq:
            a=float(v[col])
            n+=np.asarray([a*truth,a*(1-truth),(1-a)*truth,(1-a)*(1-truth)])
        return n/len(seq)
    groups=defaultdict(list)
    for j,row in enumerate(rows):
        groups[row[0] if unique else j].append(row)
    values=np.stack([totals(seq) for seq in groups.values()])
    tp,fp,fn,tn=values.sum(0)
    return dict(total=len(groups),tp=float(tp),fp=float(fp),fn=float(fn),tn=float(tn),
                support=int((values[:,:2].sum(1)>0).sum()),
                invalid_support=int((values[:,1]>0).sum()),
                precision=float(tp/(tp+fp)) if tp+fp else None,
                recall=float(tp/(tp+fn)),correct_action=float((tp+tn)/len(groups)))


def report(items):
    return {key:{name:table(i,items,unique) for i,name in enumerate(CHOICES)}
            for key,unique in (("repeated",False),("unique",True))}


def disputes(records):
    with np.load(SOURCE/"events.npz",allow_pickle=False) as ref:
        rows,events=ref["rows"],ref["events"]
    items=[]
    result={}
    last=json.loads((HERE.parent/"phase134"/"recorded"/"candidates.json").read_text())
    for c in range(2):
        r=records["N",c][0]
        log=r["log"]
        oracle=records["O",c][0]["log"]
        batch=[]
        by_source=defaultdict(int)
        for j,s,i in np.argwhere(log[...,2]==1):
            t=r["order"][j,s]
            loc=np.flatnonzero((rows[:,0]==c)&(rows[:,1]==t)&(rows[:,2]>=8)&(rows[:,2]<16))
            idx,y,_,u,v,q,gate=map(int,log[j,s,i])
            h=loc[idx]
            assert rows[h,2]==8+i
            field=loc[(rows[loc,2]==rows[h,2])&(rows[loc,4]==rows[h,4])]
            assert events[field].sum()==1
            first=rows[field[events[field]][0],3]
            too_late=rows[h,3]>first
            valid=int((not too_late) and y==int(events[h]))
            assert valid==oracle[j,s,i,6]
            by_source["out_of_risk" if too_late else ("valid" if valid else "wrong")]+=1
            batch.append(((c,t,idx),valid,(1,0,u,v,u*v,q,gate,1-gate,valid)))
        x=report(batch)
        old=last[f"N{c}"][0]
        assert x["unique"]["all"]["total"]==old["distinct_conflict"]
        assert x["unique"]["all"]["tp"]==old["distinct_valid_conflict"]
        assert by_source["valid"]==old["valid_conflict"]
        assert by_source["out_of_risk"]==old["conflict_after_first"]
        x["causes"]=dict(by_source)
        result[str(c)]=x
        items.extend(batch)
    result["combined"]=report(items)
    return result


def sensitivity():
    # Keep all six terminal omissions in the primary analysis.
    ref,_=answers(OUT,"fresh",NEW,1,0)
    loc=json.loads((OUT/"local_ids.json").read_text())
    specs=json.loads((OUT/"inputs.json").read_text())["specs"]
    keep=[np.array([y[-1].all() for y in task]) for task in ref[0]]
    missing=[int((~v).sum()) for v in keep]
    missing_in_call=0
    for t,ok in enumerate(keep):
        for d in np.flatnonzero(~ok):
            f,j,k,n=loc[t][d]
            doc=read(f"dialogues_{f:03d}")[j]
            frames=doc["turns"][2*n-1]["frames"]
            call=next(z["service_call"] for z in frames if z.get("service_call"))
            for h in np.flatnonzero(~ref[0][t][d][-1]):
                missing_in_call+=int(specs[k]["fields"][h][0] not in call["parameters"])
    out=dict(omissions=missing,omissions_also_absent_from_call=missing_in_call)
    for c in range(2):
        for m in "NOSG":
            with np.load(P/f"{m}{c}.npz",allow_pickle=False) as z:
                a=z["fresh"].astype(float)
            data=[a[:,:,t,:len(ok)][:,:,ok].mean((0,2)) for t,ok in enumerate(keep[:8])]
            out[m+str(c)]=(np.mean(data,axis=0)*100).tolist()
    return out


if __name__=="__main__":
    records=sealed(True)
    result=disputes(records)
    result["sensitivity"]=sensitivity()
    for k,x in result["combined"].items():
        for v in ("prefix","later","trial","gate"):
            print(k,v,{i:round(j,4) if isinstance(j,float) else j for i,j in x[v].items()})
    (P/"judgments.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
