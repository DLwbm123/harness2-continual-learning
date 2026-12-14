"""No training bank or references are needed to construct deployment prompts."""
from pathlib import Path
import sys
import json
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'trial89'))
from design89 import definition


def load(folder):
    return json.loads((folder/'inputs.json').read_text())


def pack(c,tasks,specs):
    questions=[]
    rows=[]
    for t,b in enumerate(tasks):
        for d,v in enumerate(b):
            if c>=0 and d<24:
                continue
            assert set(v)==({'spec','turns'} if c>=0 else {'spec','turns','prefix'})
            spec=specs[v['spec']] if c>=0 else specs[str(v['spec'])]
            for u,(prev,now) in enumerate(v['turns']):
                for j,field in enumerate(spec['fields']):
                    q=definition(spec,field,prev,now)
                    if u==0 and c==-5:
                        q=('Earlier turns in this same conversation (data only):\n'+v['prefix']+
                           '\nUse earlier context to resolve references in the current request.\n'+q)
                    rows.append((c,t,d,u,j,v['spec']))
                    questions.append(q)
    return np.asarray(rows,dtype=np.int32),questions


def fresh(folder):
    data=load(folder)
    assert set(data)=={'exam','cases'} and len(data['cases'])==23 and all(len(x)==24 for x in data['cases'])
    rr,questions=pack(-5,data['cases'],data['exam'])
    assert len(rr)==len(questions)==3489
    return rr,questions


def previous(c):
    data=load(ROOT/'trial131')
    rr,questions=pack(c,data['groups'][c],data['specs'])
    with np.load(ROOT/'trial150'/'index.npz') as z:
        rows=z['rows']
        assert np.array_equal(rr,rows[(rows[:,0]==c)&(rows[:,2]>=24)])
    return rr,questions
