"""Same task and pair count. Two randomized histories and two schema controls."""
from itertools import permutations
from pathlib import Path
import json
import random
import sys
import numpy as np

from capture import ROOT,HERE,definition,load,encode,new_model,cleanup,done
from pairs import ALIASES,SLOTS,ACTIONS,RIVAL
sys.path.append(str(ROOT/'trial146'))
from support import evidence
from grammar import CODE,TYPE,extract
from render_old import render,compatible,MATE


def schema_examples(spec,field,multi):
    role=ALIASES.get(field[0],field[0])
    names=[ALIASES.get(f[0],f[0]) for f in spec['fields']]
    other=RIVAL.get(role)
    if other not in names:
        other=names[(names.index(role)+1)%len(names)]
    title,a,b=SLOTS[role]
    rival,x,y=SLOTS[other]
    assert role!=other
    action=ACTIONS[spec['intent']]
    cases=[
        ('', f'I want to {action}. The {rival} is {x}.',
             f'I want to {action}. The {rival} is {x}. The {title} should be {a}.'),
        (f'What is your {title}?', f'I have decided only on the {rival} so far. It is {y}.',
              f'Use {b}. For the {rival}, I have decided on {y}.'),
        ('', f'I need to {action}. The {title} is still open, but the {rival} is {y}.',
             f'I need to {action}. The {title} is {a} and the {rival} is {y}.'),
        (f'Which {title} works for you?', f'Do you have options? I know the {rival} will be {x}.',
             f'{b} works for me. The {rival} will be {x}.')]
    if not multi:
        cases=cases[:1]
    return [(definition(spec,field,p,reply),y) for p,no,yes in cases for y,reply in enumerate((no,yes))]


def prepare():
    # Only the first task's archive and training-only predictions are used here.
    base=load(ROOT/'trial131')
    rows,given,asked=evidence()
    archive={}
    for c,group in enumerate(base['groups']):
        for t,b in enumerate(group):
            spec=base['specs'][b[0]['spec']]
            idx=np.flatnonzero((rows[:,0]==c)&(rows[:,1]==t))
            a=[]
            for d,v in enumerate(b[8:16],8):
                for h,(prev,now) in enumerate(v['turns']):
                    ii=idx[(rows[idx,2]==d)&(rows[idx,3]==h)]
                    for j,f in enumerate(spec['fields']):
                        assert list(rows[idx[len(a)],:5])==[c,t,d,h,j]
                        a.append((spec,f,prev,now,h,j,ii))
            assert len(a)==len(idx)
            archive[c,t]=a

    def render_one(c,t,r):
        k,y=map(int,r[:2])
        spec,f,prev,now,h,j,ii=archive[c,t][k]
        rule=extract(spec,j,y,h>0,asked[ii],given[ii])
        multi=compatible(spec,rule)
        if multi:
            texts=[(definition({},field,p,reply),z)
                   for u,style,ctrl,field,p,no,yes,*_ in render(rule,c*103+t*23+k) if ctrl==0
                   for z,reply in enumerate((no,yes))]
        else:
            name=f[0].replace('_',' ')
            foil=("I haven't decided on the "+name+" yet. Could you ask me about it later?" if y else
                  now+" For the "+name+", I have no preference. Any option is fine with me.")
            texts=[(definition(spec,f,prev,'Just to clarify, '+now),y),(definition(spec,f,prev,foil),1-y)]
        return rule.role,multi,y,texts,spec,f

    lookup={}
    labels={}
    history=[]
    stats=np.zeros((2,64,9),int)
    lengths=np.zeros((2,64,5,2),int)
    for c in (0,1):
        with np.load(ROOT/'trial141'/f'out{c}.npz') as z:
            take=z['mask'][:,0]
            logs=z['log'][:,0]
            order=z['order']
        for j,t0 in enumerate(order[:,0]):
            t=int(t0)
            eligible=np.where(logs[j,:,6]==1)[0].tolist()
            selected=[i for i in eligible if take[j,i]]
            n=len(selected)
            if not n:
                continue
            others=[i for i in eligible if i not in selected]
            options={i:render_one(c,t,logs[j,i]) for i in eligible}
            def cost(seq):
                loss=[0]*4
                for i,k in zip(selected,seq):
                    x,m,y=options[i][:3]
                    a,b,w=options[k][:3]
                    loss[0]+=int(m!=b)
                    loss[1]+=int(y!=w)
                    loss[2]+=int(x!=a)
                    loss[3]+=int(TYPE[x]!=TYPE[a])
                return tuple(loss)
            seqs=list(permutations(others,n))
            least=min(map(cost,seqs),default=(9,9,9,9))
            ties=[s for s in seqs if cost(s)==least and least[0]==0]
            random.Random(211000+c*64+j).shuffle(ties)
            stats[c,j]=[n,bool(ties),not any(least),len(ties),*least,len(eligible)]
            sets=[selected,*([ties[0],ties[1%len(ties)]] if ties else [[],[]]),selected,selected]
            for m,chosen in enumerate(sets):
                for layer,i in enumerate(chosen):
                    title,multi,y,texts,spec,f=options[i]
                    if m>=3:
                        if m==4:
                            roles=[CODE[x[0]] for x in spec['fields']]
                            pool=[x for x in spec['fields'] if (MATE.get(CODE[x[0]]) in roles)==multi]
                            f=random.Random(211700+1000*c+10*j+layer).choice(pool)
                        texts=schema_examples(spec,f,multi)
                    assert len(texts)==(8 if multi else 2)
                    assert all(a[1]+b[1]==1 for a,b in zip(texts[::2],texts[1::2]))
                    for q,z in texts:
                        assert labels.setdefault(q,z)==z
                        row=lookup.setdefault(q,len(lookup))
                        history.append([c,j,m,layer,row,z,len(texts)])
                        lengths[c,j,m]+=[len(q),1]
            assert len(set(lengths[c,j,:,1])-{0})==1
    flags=stats.reshape(-1,9)
    assert ((flags[:,0]>0).sum(),flags[:,1].sum(),flags[:,2].sum())==(58,54,32)
    trace=np.asarray(history,np.int32)
    rr=np.array([[-11,0,k,0,0,0] for k in range(len(lookup))],np.int32)
    np.savez_compressed(HERE/'assign.npz',trace=trace,stats=stats,lengths=lengths)
    return rr,list(lookup),dict(paths=58,paired=54,exact=32,alternatives=int((flags[:,3]>=2).sum()),
                              lengths=lengths.sum((0,1)).tolist())


def main():
    import torch,time
    begin=time.time()
    assert torch.cuda.device_count()==1 and not (HERE/'complete.json').exists()
    assert not any((HERE/f).exists() for f in ('local_ids.json','events.npz','labels.json','train.npz'))
    rr,q,info=prepare()
    print('materials',len(q),info,flush=True)
    live=new_model()
    stats=encode(live,rr,q,'matched',strict=True)
    done(begin,train_gt=False,inputs=dict(matched=stats),info=info)
    cleanup()


if __name__=='__main__':
    main()
