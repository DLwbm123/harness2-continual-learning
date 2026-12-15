"""Recompute operation-weighted changes and intervals from anonymized outcomes."""
from pathlib import Path
import numpy as np
import sys
import json
HERE=Path(__file__).resolve().parent
PUB=HERE/'recorded'
sys.path.insert(0,str(HERE.parent/'phase153'))
from compare import old_stats,interval


def summarize(n,primary='D',layout=0):
    with np.load(PUB/f's{n}_0.npz') as x:
        arms=x['arms'].tolist()
        nconds=len(x['transfer'])
        dims=x['transfer'].shape[-2:]
    out=dict(arms=arms,dimensions=dims,layout=layout)
    for cond in range(nconds):
        panels=[]
        for c in (0,1):
            with np.load(PUB/f's{n}_{c}.npz') as z:
                assert z['arms'].tolist()==arms
                a=z['transfer'][cond,:,:,layout]
                group=old_stats(z['post'][cond],z['final'][cond],z['order'])
                group['new']=a.mean((0,3))*100
                panels.append(group)
        values={k:np.stack([p[k] for p in panels]) for k in ('new','endpoint','all7_forget','first_forget')}
        record=dict(average={k:x.mean((0,2)).tolist() for k,x in values.items()},pairs={})
        print(n,layout,cond,dims,' '.join(arms))
        for k in values:
            print(k,np.round(record['average'][k],4))
        for i,arm in enumerate(arms):
            for j,base in enumerate(arms):
                if arm==base or not ((n in (196,199) and arm in ('H0','Hc','H','F0','F','R','Z','S0') and
                                      base in ('P','O','F','Z','A','H','H0','P0','Pc','F0','Fc','Z0','Zc','Rc','R0')) or arm==primary or base=='P' or (n>=190 and arm=='F' and base in ('Z','V')) or (arm=='D' and base in ('A','S','M','O','G'))):
                    continue
                row={}
                for k,x in values.items():
                    delta=x[:,i]-x[:,j]
                    result=[interval(a) for a in delta]
                    if k=='new':
                        result.append(interval(delta.mean(0)))
                    row[k]=result
                record['pairs'][arm+'-'+base]=row
                if arm==primary or base=='P' or (n>=190 and arm=='F' and base in ('Z','V')):
                    fmt=[round(z['mean'],4) for z in row['new']]
                    ci=np.round(row['new'][2]['ci'],3)
                    old=np.round([z['mean'] for z in row['endpoint']],3)
                    print(arm+'-'+base,fmt,ci,'old',old)
        out[str(cond)]=record
    return out


def write_json(path,data):
    # Keep each small group together so a result comparison stays reviewable in Git.
    def lines(obj,level=0):
        one=json.dumps(obj,separators=(',',':'),allow_nan=False)
        if len(one)<=1100 or not isinstance(obj,(list,dict)):
            return one
        indent='  '*level
        sub=indent+'  '
        if isinstance(obj,list):
            left,right='[',']'
            items=[lines(x,level+1) for x in obj]
        else:
            left,right='{','}'
            items=[json.dumps(k)+': '+lines(x,level+1) for k,x in obj.items()]
        return left+'\n'+sub+(',\n'+sub).join(items)+'\n'+indent+right
    path.write_text(lines(data)+'\n')


def write(n,primary='D'):
    with np.load(PUB/f's{n}_0.npz') as x:
        num=x['transfer'].shape[3]
    out=[summarize(n,primary,k) for k in range(num)]
    write_json(PUB/f's{n}.json',out)


if __name__=='__main__':
    write(170)
    write(174,'R')
    write(178,'L')
    write(181,'D')
    write(184,'B')
    write(187,'R')
    write(190,'H')
    write(193,'S')
    write(196,'S')
    write(199,'S')
