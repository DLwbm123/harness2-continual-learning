"""Causal training-only field selection and equal-volume offline assignment controls."""
import random
import numpy as np
import torch
from torch.nn import functional as F
from runner import ROOT,extend,m,tr,prior
from probe import context,pair
from stream import neutral,center
from write import rebuild
from sources import material


def load(cache):
    with np.load(ROOT/'trial211'/'assign.npz') as f:
        trace=f['trace']
    first,_=extend(cache,211,'matched')
    extra,_=extend(cache,220,'catalog')
    with np.load(ROOT/'trial220'/'registry.npz') as f:
        roles=f['table']
    prev=roles[:,4].copy()
    roles[prev>=0,4]=first[prev[prev>=0]]
    roles[prev<0,4]=extra[-1-prev[prev<0]]
    trace[:,4]=first[trace[:,4]]
    blocks={}
    for code in np.unique(roles[:,0]):
        part=roles[roles[:,0]==code]
        blocks[int(code)]=[part[part[:,1]==j] for j in range(1+int(part[:,1].max()))]
    return trace,context(cache),blocks


def shifted(order,j,offset):
    group=np.where(order[:,0]==order[j,0])[0]
    assert len(group)==8
    location=list(group).index(j)
    return group[(location+offset)%8]


def generic(plan,pieces):
    n=len(pieces)
    assert n in (1,2)
    i,p,w=plan
    ids=np.concatenate([g[:,4] for g in pieces])
    y=np.concatenate([g[:,5] for g in pieces])
    assert np.array_equal(y.reshape(-1,2),np.tile([0,1],(len(y)//2,1)))
    extra=np.concatenate([np.full(len(g),.25/len(g)/n) for g in pieces])
    return (np.r_[i,ids],torch.cat([p,prior.tensor(y)]),torch.cat([w*.75,prior.tensor(extra)]))


@torch.no_grad()
def ranking(cache,axis,prefix,fit,j,c,fields):
    positions=cache.rr[fit]
    assert len(fit)==12*fields and len(prefix)==4
    assert (positions[:,3]==0).all() and (positions[:,0]==-12).all()
    assert (positions[:,2]==np.arange(fields).repeat(12)).all()
    state=m.cat([tr.project(tr.row(x,axis),axis) for x in prefix])
    z=cache.score(state,cache.batch(fit)).double()
    loss=F.softplus(-pair(z)).reshape(4,fields,6)
    early=loss[:2].amin(0)
    late=loss[2:].amin(0)
    persistence=(late-early).clamp_min(0).mean(-1).cpu().numpy()
    today=loss[-1].mean(-1).cpu().numpy()
    uniform=random.Random(218000+64*c+j).randrange(fields)
    selected=int(persistence.argmax()) if persistence.max()>0 else uniform
    recent=int(today.argmax())
    return (uniform,selected,recent),[float(persistence.max()),float(persistence[uniform]),
           float(today[recent]),float(today[selected]),float(today[uniform])]


def opportunities(cache,bank,c,j,current,axis,prefix):
    trace,sets,catalog=bank
    source=cache.rr[current(0)[0][0],5]
    roles=catalog[int(source)]
    plan=current(4)
    indices,weak=ranking(cache,axis,prefix,sets[source][0],j,c,len(roles))
    fixed=[generic(plan,[roles[k][:2]]) for k in indices]
    out=dict(zip(('A','E','I'),fixed))
    schedule=[]
    def use(index,m):
        return trace[(trace[:,0]==c)&(trace[:,1]==index)&(trace[:,2]==m)]
    for tag,offset in [('U',0),('M',1),('N',3)]:
        source_j=shifted(cache.order,j,offset)
        rows=use(source_j,4)
        dose=len(np.unique(rows[:,3]))
        schedule.extend([dose,len(rows)//2])
        out[tag]=material(plan,rows,dose) if dose else None
    if out['U'] is not None:
        rows=use(j,3)
        out['J']=material(plan,rows,schedule[0])
        pattern=use(j,4)
        for name,seed in [('U',211700),('Q',321700),('R',431700)]:
            seq=[]
            for layer in range(schedule[0]):
                size=(pattern[:,3]==layer).sum()
                pool=[g for g in roles if len(g)==size]
                seq.append(random.Random(seed+1000*c+10*j+layer).choice(pool))
            lesson=generic(plan,seq)
            if name=='U':
                assert np.array_equal(out[name][0],lesson[0])
                assert torch.equal(out[name][1],lesson[1]) and torch.equal(out[name][2],lesson[2])
            out[name]=lesson
    else:
        out.update(J=None,Q=None,R=None)
    info=dict(schedule=np.array(schedule),selection=np.array(indices),weak=np.array(weak))
    return out,info


def write(p,f,z,axis):
    h=center(p,f,z)
    wanted=tr.row(p,axis)+(tr.row(f,axis)-tr.row(z,axis))
    t,v=rebuild(h,axis,wanted)
    return (f,z,h,t),v


def teach(start,step,current,p,axis,items):
    memo={}
    outputs={}
    diagnostics={}
    offset=len(current(4)[0])
    for name,lesson in items.items():
        if lesson is None:
            outputs[name]=(p,)*4
            diagnostics[name]=np.zeros(4)
            continue
        key=tuple(lesson[0][offset:]),tuple(lesson[1][offset:].tolist()),tuple(lesson[2][offset:].tolist())
        if key not in memo:
            f=step(step(start,4,lesson),5)
            z=step(step(start,4,neutral(lesson,current(4))),5)
            states,info=write(p,f,z,axis)
            memo[key]=states,info.cpu().numpy()
        outputs[name],diagnostics[name]=memo[key]
    return outputs,diagnostics
