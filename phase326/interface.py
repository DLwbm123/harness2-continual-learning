"""Shared ordering and public state. A simulator win bit is never consumed by this module."""
from pathlib import Path
import random
from common import OUT,load
from core import observe

ROLE='B'
OUTPUT=OUT
STREAMS=(3128800,3129800)
BATCHES=5
WIDTH=8

def items(b):
    seq=load(Path('sets.json'))
    assert len(seq)==40 and b in range(BATCHES)
    return [(i,seq[i]['source']) for i in range(b*WIDTH,(b+1)*WIDTH)]

def jobs(side):
    for h in (0,1):
        for b in range(BATCHES):
            if (b+h)%2!=side:continue
            order='UVD' if (b+2*h)%4 in (0,3) else 'DVU'
            for arm in order:yield b,h,arm

def add(s,k,n=1):
    s['stats'][k]=s['stats'].get(k,0)+n

def initial(obs,uid,h):
    st=dict(actions=[],obs=[],menus=[],full=[obs[0]],done=False,
            draw=random.Random(STREAMS[h]+uid),stats={},uid=uid)
    observe(st,[obs[0],list(obs[1])],0)
    return st

def record(st,cmd,out,t):
    assert len(st['actions'])==t and cmd in st['menu'] and not st['done']
    st['menus'].append(sorted(st['menu']))
    st['actions'].append(cmd)
    after,flag=out
    assert flag is None
    if after is None:st['done']=True
    else:
        st['full'].append(after[0])
        observe(st,[after[0],list(after[1])],t+1)

def snapshot(st):
    return {k:st[k] for k in ('uid','menus','full','actions','goal','stats','done')}

def expected_prefix(st,arm):
    assert arm in 'UVD'
    point=st['point']
    if point is None:return st['actions']
    t=point['turn']
    assert st['actions'][t]==point['original'] and point['alt']!=point['original']
    return st['actions'][:t]+[point['alt'] if arm=='V' else point['original']]
