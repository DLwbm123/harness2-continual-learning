"""Read-only analysis after scoring. Reconstruct teaching and audit first-turn mistakes."""
import json
from collections import defaultdict
import numpy as np
from seal import OUT,HERE,sealed
from labels import answers
from policy import ARMS,JOINT

P=HERE/"recorded"


def fields(rows):
    links=defaultdict(list)
    for i,(c,t,d,u,j) in enumerate(rows):
        links[c,t,d,j].append(i)
    return links


def archive(c,mode,rows,g,b,q,ask,event):
    summary=np.zeros((8,2,8,2,16))
    safe_count=total=correct=negatives=mistaken=0
    for (co,t,d,j),idx in fields(rows).items():
        if co!=c or d<8:
            continue
        target=event[idx].argmax()
        assert event[idx].sum()==1
        if g[idx[0]]==0:
            negatives+=1
            mistaken+=int(b[idx[0]]>=.5 and target!=0)
        last=max(j for j,i in enumerate(idx) if ask[i]>=.8)
        for pos,i in enumerate(idx):
            total+=1
            known=pos<last or pos==last==len(idx)-1
            if known:
                safe_count+=1
                correct+=int((pos<last and pos<target) or (pos==last==target))
            for scheme in range(2):
                if mode!="N":
                    m,wt=float(pos==target),float(pos<=target)
                elif scheme==0:
                    m,wt=b[i],b[idx[pos:]].sum()
                else:
                    m,wt=float(known and pos==last),float(known)
                summary[t,scheme,d-8,:,g[i]]+=np.array([m-q[i]*wt,wt])
    return summary,dict(known=safe_count,total=total,agree=correct,
                        three_no=negatives,proxy_false_first=mistaken)


def reconstruction(r,mode,group,signals):
    rows,g,b,q,ask,event=signals
    a,coverage=archive(group,mode,*signals)
    error=0.
    for j,seq in enumerate(r["order"]):
        for t in range(8):
            ref=np.zeros((len(ARMS),2,16))
            if t:
                ref[1]=a[seq[:t],0].sum((0,1))
            for s in range(max(t-3,0)):
                source=a[seq[s]]
                masks=r["masks"][j,:,s]
                for i in range(2,len(ARMS)):
                    ref[i]+=source[int(i>=4),masks[i]].sum(0)
            error=max(error,float(np.max(np.abs(ref[:,0]/(4.+ref[:,1])-r["shifts"][j,t]))))
    assert error<1.e-10
    out=np.zeros((len(ARMS),7))
    per_task=[]
    for task in range(8):
        ids=[x for (c,t,d,j),x in fields(rows).items() if c==group and t==task and d<8]
        idx=np.full((len(ids),8),-1)
        for i,x in enumerate(ids):
            idx[i,:len(x)]=x
        seqpos=np.argmax(r["order"]==task,axis=1)
        use=np.flatnonzero(seqpos>=4)
        k=seqpos[use]
        shifts=r["shifts"][use,k]
        p=(q[idx]+shifts[:,:,g[idx]]).clip(.01,.99)*(idx>=0)
        survival=np.cumprod(1.-p,axis=-1)
        f=p*np.concatenate((np.ones_like(survival[...,:1]),survival[...,:-1]),axis=-1)
        v=np.sqrt(f*b[idx])
        mass=v/v.sum(-1,keepdims=True)
        truth=event[idx]&(idx>=0)
        if mode=="G":
            mass=.5*(mass+truth)
        good=(mass.argmax(-1)==truth.argmax(-1))
        flip=(mass.argmax(-1)!=mass[:,0:1].argmax(-1))
        tv=np.abs(mass-mass[:,0:1]).sum(-1)/2
        stored=r["effects"][use,k]
        assert np.array_equal(flip.sum(-1),stored[...,3])
        assert np.allclose(stored[...,2],tv.sum(-1),atol=1.e-10,rtol=0.)
        recovered=good&~good[:,0:1]
        lost=~good&good[:,0:1]
        unique=lost[:,JOINT].any(0)
        cases={ids[k][0] for k in np.flatnonzero(unique)}
        affected_dialogues={int(rows[h,2]) for h in cases}
        per_task.append(dict(lost=int(lost[:,JOINT].sum()),lost_to_first=int((lost[:,JOINT]&(mass[:,JOINT].argmax(-1)==0)).sum()),
                             distinct_fields=int(unique.sum()),distinct_dialogues=len(affected_dialogues),
                             fixed=int(recovered[:,JOINT].sum()),distinct_fixed_fields=int(recovered[:,JOINT].any(0).sum()),
                             orders=int(lost[:,JOINT].any(-1).sum())))
        error_after=((mass-truth)**2).sum(-1)
        for col,x in enumerate((np.ones_like(good),flip,recovered,lost,lost&(mass.argmax(-1)==0),
                                error_after,error_after-error_after[:,0:1])):
            out[:,col]+=x.sum((0,2))
    quality={}
    for name,(n,changes,fix,loss,premature,brier,delta) in zip(ARMS,out):
        quality[name]=dict(n=int(n),flips=int(changes),fixed=int(fix),lost=int(loss),
                           lost_to_first=int(premature),brier=float(brier/n),brier_change=float(delta/n))
    return dict(rule_max_error=error,coverage=coverage,quality=quality,loss_by_task=per_task)


def heldout(r,truth,c,m):
    y=np.zeros((64,len(ARMS)+1,8,32),dtype=bool)
    missing=present=0
    fp=np.zeros(len(ARMS)+1)
    fn=fp.copy()
    first_errors=np.zeros_like(y)
    for j,seq in enumerate(r["order"]):
        start=0
        for i,t in enumerate(seq):
            for d,label in enumerate(truth[t]):
                pred=r["final"][j,:,start:start+label.size].reshape((-1,*label.shape))
                observed=np.logical_or.accumulate(pred,axis=1)
                y[j,:,i,d]=(observed==label).all((1,2))
                first=pred[:,0]&~label[0]
                first_errors[j,:,i,d]=first.any(-1)
                fp+=first.sum(-1)
                fn+=(~pred[:,0]&label[0]).sum(-1)
                missing+=int((~label[0]).sum())
                present+=int(label[0].sum())
                start+=label.size
        assert start==r["final"].shape[-1]
    with np.load(P/f"{m}{c}.npz",allow_pickle=False) as z:
        assert np.array_equal(z["final"],y)
    result={}
    for i,arm in enumerate(ARMS):
        lost=y[:,0]&~y[:,i]
        result[arm]=dict(absent=missing,present=present,false_positive=int(fp[i]),
                         false_negative=int(fn[i]),lost=int(lost.sum()),
                         lost_with_first_fp=int((lost&first_errors[:,i]).sum()))
    return result


def main():
    records=sealed(True)
    truth,_,_=answers(False)
    x=json.loads((OUT/"train_signals.json").read_text())
    vals=[np.asarray(x[k]) for k in ("idx","g","b","q","question")]
    with np.load(OUT/"events.npz",allow_pickle=False) as z:
        use=z["rows"][:,2]<16
        assert np.array_equal(z["rows"][use,:5],vals[0])
        vals.append(z["events"][use])
    d={}
    for (m,c),(r,_) in records.items():
        result=reconstruction(r,m,c,vals)
        result["heldout"]=heldout(r,truth[8*c:8*c+8],c,m)
        d[m+str(c)]=result
        print(m,c,result["coverage"],result["quality"]["joint"])
    (P/"diagnosis.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
