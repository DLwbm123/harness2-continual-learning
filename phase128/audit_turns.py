"""Offline audit of why a question-based proxy assigns mass to turn one."""
from collections import Counter,defaultdict
import json
import numpy as np
from seal import HERE,OUT
from select_rows import read

P=HERE/"recorded"


def action_counts(rows,b,g,events,locations,inputs):
    matches=(rows[:,2]>=8)&(g==0)
    by_file=defaultdict(list)
    counters=[Counter(),Counter()]
    for k in np.flatnonzero(matches):
        c,t,d,u,j=rows[k]
        assert u==0 and not events[k]
        i,z,s,n=locations[c*8+t][d]
        by_file[i].append((k,c,t,d,j,z,s,n))
    for i,parts in by_file.items():
        docs=read(f"dialogues_{i:03d}")
        for k,c,t,d,j,z,s,n in parts:
            spec=inputs["specs"][s]
            fld=spec["fields"][j][0]
            # Only logged assistant turns that precede another user turn in the prefix.
            ask=[]
            first=None
            for turn in range(n):
                user=docs[z]["turns"][2*turn]
                if first is None and any(f["state"]["slot_values"].get(fld) for f in user["frames"]
                                         if f["service"]==spec["service"]):
                    first=turn
                if turn<n-1:
                    req=any(a["act"]=="REQUEST" and a.get("slot")==fld
                            for f in docs[z]["turns"][2*turn+1]["frames"] if f["service"]==spec["service"]
                            for a in f["actions"])
                    if req:
                        ask.append(turn)
            assert 0<first<n
            a=counters[c]
            a["n"]+=1
            a["no_request_before_provision"]+=int(not any(x<first for x in ask))
            a["no_request"]+=int(not ask)
            a["true_first_turn_sum"]+=first+1
            if b[k]>=.5:
                a["weak_first"]+=1
                a["weak_first_no_request"]+=int(not ask)
                a["weak_first_with_request"]+=int(bool(ask))
                a["weak_first_with_request_before_provision"]+=int(any(x<first for x in ask))
                a["weak_first_user_turn_sum"]+=first+1
    return [dict(z) for z in counters]


def target_shift(rows,q,b,g,events,c):
    with np.load(OUT/"129"/f"outN{c}.npz",allow_pickle=False) as z:
        orders=z["order"]
        table=z["rules"][:,:,1]
        check=z["effects"]
    groups=defaultdict(list)
    for k,(r,t,d,u,j) in enumerate(rows):
        if c==r and d<8:
            groups[t,d,j].append(k)
    counts=Counter()
    all_changes=np.zeros_like(check)
    for (t,d,j),idx in groups.items():
        at=np.argmax(orders==t,axis=1)
        assert (at==0).sum()==8
        delta=table[np.arange(64),at][:,g[idx]]
        def targets(prob):
            p=prob.clip(.01,.99)
            forward=p*np.column_stack([np.ones(len(p)),(1-p[:,:-1]).cumprod(1)])
            v=np.sqrt(forward*b[idx])
            return v/v.sum(1,keepdims=True)
        raw=targets(q[None,idx])
        taught=targets(q[None,idx]+delta)
        before=raw.argmax(1)[0]
        after=taught.argmax(1)
        actual=events[idx].argmax()
        assert events[idx].sum()==1
        changed=after!=before
        tv=.5*np.abs(raw-taught).sum(1)
        all_changes[np.arange(64),at]+=np.column_stack([np.ones(64),tv>1e-10,tv,changed])
        bad=(after!=actual)&(before==actual)
        counts["changed"]+=int(changed.sum())
        counts["correct_to_incorrect"]+=int(bad.sum())
        counts["incorrect_to_correct"]+=int(((after==actual)&(before!=actual)).sum())
        counts["correct_to_premature_first"]+=int((bad&(after==0)).sum())
        counts["correct_to_premature_first_unanimous_no"]+=int((bad&(after==0)&(g[idx[0]]==0)).sum())
        counts["earlier"]+=int((after<before).sum())
        counts["later"]+=int((after>before).sum())
        counts["earlier_to_turn_one"]+=int((changed&(after==0)).sum())
    assert np.allclose(all_changes,check,rtol=1.e-12,atol=1.e-12)
    return dict(counts)


def illustration(rows,q,b,g,events,locs,inputs):
    # First two-turn fitting field with an explicit request, unanimous first-turn
    # rejection, weak first-turn mass >= .5 and a correct-to-incorrect target flip.
    for c in range(2):
        with np.load(OUT/"129"/f"outN{c}.npz",allow_pickle=False) as z:
            orders=z["order"]
            table=z["rules"][:,:,1]
        for k in np.flatnonzero((rows[:,0]==c)&(rows[:,2]<8)&(g==0)&(b>=.5)&~events):
            _,t,d,_,j=rows[k]
            ix=np.flatnonzero((rows[:,0]==c)&(rows[:,1]==t)&(rows[:,2]==d)&(rows[:,4]==j))
            if len(ix)!=2 or not events[ix[1]]:
                continue
            i,z,s,n=locs[c*8+t][d]
            spec=inputs["specs"][s]
            fld=spec["fields"][j][0]
            doc=read(f"dialogues_{i:03d}")[z]
            asks=[a.get("slot") for f in doc["turns"][1]["frames"] if f["service"]==spec["service"]
                  for a in f["actions"] if a["act"]=="REQUEST"]
            if fld not in asks:
                continue
            def target(prob):
                p=prob.clip(.01,.99)
                v=np.sqrt(p*np.array([1,1.-p[0]])*b[ix])
                return v/v.sum()
            before=target(q[ix])
            if before.argmax()!=1:
                continue
            for j,order in enumerate(orders):
                at=order.tolist().index(t)
                delta=table[j,at,g[ix]]
                after=target(q[ix]+delta)
                if after.argmax()==0:
                    return dict(intent=spec["intent"],field=fld,requested_fields=len(asks),
                                request_probability=float(b[ix][1]),first_text_probability=float(q[k]),
                                first_shift=float(delta[0]),before=float(before[0]),after=float(after[0]))
    return None


if __name__=="__main__":
    x=json.loads((OUT/"train_signals.json").read_text())
    rows,q,b,g=[np.array(x[k]) for k in ("idx","q","b","g")]
    with np.load(OUT/"events.npz",allow_pickle=False) as z:
        assert np.array_equal(rows,z["rows"][:,:5])
        events=z["events"]
    locs=json.loads((OUT/"train_ids.json").read_text())
    inputs=json.loads((OUT/"inputs.json").read_text())
    report=dict(example=illustration(rows,q,b,g,events,locs,inputs),
                archive=action_counts(rows,b,g,events,locs,inputs),
                fit=[target_shift(rows,q,b,g,events,c) for c in range(2)])
    print(report)
    (P/"turns.json").write_text(json.dumps(report,indent=2)+"\n")
