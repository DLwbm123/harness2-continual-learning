"""Small shared contracts. No checkpoints or task contents are exported by the report."""
import json
import math
import os
from pathlib import Path
import time

OUT=Path('output')
LIMIT=16
GROUP=4
N=2*GROUP
T=.85
WIDTH=640
ORDERS={'5':(0,1),'7':(1,0)}
BUDGET=42000

def config():
    device=os.environ['SLOT']
    stage=int(os.environ['LEVEL'])
    assert os.environ['CUDA_VISIBLE_DEVICES']==device and stage in (0,1)
    return device,stage,ORDERS[device][stage]

def tag(device,stage):
    return f'{device}.{stage}'

def policy(device,stage):
    return Path('entryB') if not stage else OUT/('entry'+tag(device,stage))

def save(path,data):
    tmp=path.with_name(path.name+'.partial')
    tmp.write_text(json.dumps(data,allow_nan=False,separators=(',',':')))
    tmp.replace(path)

def load(path):
    return json.loads(path.read_text())

def stamp(*msg):
    print(time.strftime('%FT%TZ',time.gmtime()),*msg,flush=True)

def seed(family,i,t,attempt):
    assert family in (0,1) and 0<=i<N and 0<=t<LIMIT and attempt in (0,1,2)
    return 3140000+((family*N+i)*LIMIT+t)*3+attempt

def span(tok,prompt,final,cmd):
    """Use original token IDs. Reject a strict substring or a mixed boundary token."""
    ids=list(final.token_ids)
    def decode(n):
        return tok.decode(ids[:n],skip_special_tokens=True,clean_up_tokenization_spaces=False)
    text=decode(len(ids))
    if text.strip()!=final.text.strip() or 'Action:' not in text:return
    letter=text.rfind('Action:')+len('Action:')
    a=text.find(cmd,letter)
    if a<0:return
    b=a+len(cmd)
    if (a and text[a-1].isalnum()) or (b<len(text) and text[b].isalnum()):return
    def bound(x):
        lo,hi=0,len(ids)
        while lo<hi:
            k=(lo+hi)//2
            if len(decode(k))<x:lo=k+1
            else:hi=k
        return lo
    lo=bound(a+1)-1
    hi=bound(b)
    if not 0<=lo<hi<=len(ids) or hi-lo>48:return
    pre,post=decode(lo),decode(hi)
    if not text.startswith(pre) or not text.startswith(post):return
    if post[len(pre):].strip()!=cmd:return
    x=list(prompt)+ids[:hi]
    start=len(prompt)+lo
    if not 0<start<len(x)<=6144:return
    lp=[float(final.logprobs[j][ids[j]].logprob) for j in range(lo,hi)]
    assert all(math.isfinite(p) for p in lp)
    return dict(ids=x,start=start,raw=lp)

def targets(history):
    """Independent scene-wise scaling. Break returns at external or ambiguous commands."""
    import numpy as np
    assert 0<len(history)<=LIMIT and all(len(row)==N for row in history)
    Tn=len(history)
    q=np.zeros((Tn,N),dtype=np.float64)
    include=np.zeros_like(q,dtype=bool)
    tail=np.zeros(N,dtype=np.float64)
    for t in reversed(range(Tn)):
        for i,r in enumerate(history[t]):
            if r is None:
                tail[i]=0.
            else:
                assert 0<=r['gain']<=1.
                include[t,i]=True
                tail[i]=r['gain']+.9*tail[i]
                q[t,i]=tail[i]
    shape=(Tn,N//GROUP,GROUP)
    q=q.reshape(shape)
    active=include.reshape(shape)
    diff=(q-q.mean(2,keepdims=True))*active
    axes=(0,2)
    scale=np.sqrt((diff**2).sum(axes,keepdims=True)/active.sum(axes,keepdims=True).clip(min=1))
    adv=(diff/scale.clip(min=.05)).clip(-4,4).reshape(Tn,N)
    assert np.isfinite(adv).all()
    rows=[]
    for t,batch in enumerate(history):
        for i,row in enumerate(batch):
            if row is not None:
                rows.append(dict(**row,t=t,i=i,adv=float(adv[t,i])))
    return rows
