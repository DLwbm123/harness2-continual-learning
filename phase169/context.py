"""Pair the same clean training examples with unrelated conversational context."""
import sys
import time
import torch
import numpy as np
from capture import (ROOT,HERE,questions,training_pairs,load,definition,new_model,encode,done,cleanup)

BACKGROUND=[
    "User: Could you help me get a copy of a receipt?\nAssistant: I have sent you the receipt.\n"
    "User: Thank you. Let me make a separate request now.",
    "User: Has my earlier request gone through?\nAssistant: It is confirmed.\n"
    "User: I need your help with something unrelated as well."
]


def contextual():
    rows,qs=training_pairs(load(ROOT/'trial131'),definition)
    text=[("Earlier turns in this same conversation (data only):\n"+BACKGROUND[row[3]]+
           "\nUse earlier context to resolve references in the current request.\n"+q)
          for row,q in zip(rows,qs)]
    ids=np.asarray(rows,dtype=np.int32)
    ids[:,0]=-8
    return ids,text


def main(strict=False):
    start=time.time()
    assert torch.cuda.device_count()==1 and not (HERE/'complete.json').exists()
    assert not any((HERE/k).exists() for k in ('labels.json','events.npz','local_ids.json','train.npz'))
    rr,texts=questions(HERE)
    q,s=contextual()
    assert not set(q[:,1]).intersection(rr[:,5]) and not set(texts).intersection(s)
    live=new_model()
    info={}
    info['context']=encode(live,q,s,'context',strict=strict)
    info['primary']=encode(live,rr,texts,'primary',strict=strict)
    info['secondary']=encode(live,rr,texts,'secondary',8,strict=strict)
    done(start,train_gt=False,inputs=info)
    cleanup()


if __name__=='__main__':
    main()
