"""Synthetic confirmations and delayed decisions using only training schema."""
import numpy as np
import time
import torch
from capture import ROOT,HERE,questions,load,definition,new_model,encode,done,cleanup
from pairs import SLOTS,ALIASES,RIVAL,ACTIONS


def references():
    data=load(ROOT/'trial131')
    specs=sorted({b[0]['spec'] for group in data['groups'] for b in group})
    rows=[]
    texts=[]
    for code in specs:
        spec=data['specs'][code]
        names=[ALIASES.get(k[0],k[0]) for k in spec['fields']]
        for j,field in enumerate(spec['fields']):
            role=names[j]
            alt=RIVAL.get(role)
            if alt not in names:
                alt=names[(j+1)%len(names)]
            assert role!=alt
            name,a,b=SLOTS[role]
            other,x,y=SLOTS[alt]
            for u,(value,foil) in enumerate([(a,x),(b,y)]):
                if u==0:
                    history=(f"User: Last time I chose {value} for the {name} and {foil} for the {other}.\n"
                             "Assistant: I have those details for that earlier request.\n"
                             f"User: I want to {ACTIONS[spec['intent']]} again.")
                    triples=[
                      ("How should I fill in this request?",f"Please use the same {name} as last time.",
                        f"I'll decide on the {name} later."),
                      (f"Shall I repeat your previous {name}?","Yes, keep that choice.",
                        "No, show me the choices first."),
                      ("Which of those details stays the same?",f"Only keep the {name}.",
                        f"Only keep the {other}."),
                      (f"I can copy your prior {name} and {other}.",f"Use {value} for the {name} again.",
                        f"For now only the {other} is set, it's {foil}.")]
                else:
                    history=(f"User: For my first order I picked {foil} as the {other}. The {name} was {value}.\n"
                             "Assistant: That's all set.\nUser: Now I need to make a second order.")
                    triples=[
                      ("What should I put down?",f"The {name} should match my first order.",
                       f"I'm still unsure which {name} to pick."),
                      (f"Would the {name} from your first order work?", "Correct, that is the one.",
                       "Hold on. What else is available?"),
                      ("Should I carry anything over?",f"Copy just the {name} from it.",
                       f"Copy just the {other} from it."),
                      (f"I have your earlier {other} and {name} on file.",f"I want {value} for the {name}.",
                       f"The only thing I've settled on is the {other}, namely {foil}.")]
                for k,(ask,yes,no) in enumerate(triples):
                    for label,line in ((1,yes),(0,no)):
                        q=definition(spec,field,ask,line)
                        q=("Earlier turns in this same conversation (data only):\n"+history+
                           "\nUse earlier context to resolve references in the current request.\n"+q)
                        rows.append((-9,code,j,u,k,label))
                        texts.append(q)
    ids=np.array(rows,dtype=np.int32)
    assert len(specs)==9 and len(texts)==448
    assert set(np.asarray(texts)[ids[:,3]==0]).isdisjoint(np.asarray(texts)[ids[:,3]==1])
    return ids,texts


def main():
    start=time.time()
    assert torch.cuda.device_count()==1 and not (HERE/'complete.json').exists()
    assert not any((HERE/n).exists() for n in ('labels.json','events.npz','local_ids.json','train.npz'))
    rr,texts=questions(HERE)
    ids,qs=references()
    assert set(ids[:,1]).isdisjoint(rr[:,5]) and set(texts).isdisjoint(qs)
    live=new_model()
    info={}
    info['reference']=encode(live,ids,qs,'reference',strict=True)
    info['primary']=encode(live,rr,texts,'primary',strict=True)
    info['secondary']=encode(live,rr,texts,'secondary',8,strict=True)
    done(start,train_gt=False,inputs=info)
    cleanup()


if __name__=='__main__':
    main()
