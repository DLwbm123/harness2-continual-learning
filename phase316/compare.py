"""Fixed-set reporting. Preserve paired tasks and both fallback streams throughout."""
from pathlib import Path
import json
import sys
from collections import Counter

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'phase309'))
from analyze import family_interval

def read(p):return json.loads(p.read_text())

def base(src):
    assert src['tags'][0]=='success'
    cell=src['cells']['BG']
    order=[(f,i) for i in range(14) for f in range(6)]
    return dict(wins=[int(cell['stage'][f][i]=='0') for f,i in order],
                fallback=[int(cell['any_fallback'][f][i]) for f,i in order])

def sample(record,offset):
    return {k:record[k][offset:] for k in ('wins','fallback')}

def pair(a,b,ids):
    net=[a[i]-b[i] for i in ids]
    return dict(n=len(net),left=sum(a[i] for i in ids),right=sum(b[i] for i in ids),
                gained=net.count(1),lost=net.count(-1),pp=round(100*sum(net)/len(net),3))

def effect(rows,left,right):
    a,b=rows[left]['wins'],rows[right]['wins']
    n=len(a)
    d=[x-y for x,y in zip(a,b,strict=True)]
    result=pair(a,b,range(n))
    net=[sum(d[j::6]) for j in range(6)]
    neither=[i for i in range(n) if not rows[left]['fallback'][i] and not rows[right]['fallback'][i]]
    result.update(net_family=net,
                  exclude_family_pp=[round(100*(sum(d)-x)/(n-n//6),3) for x in net],
                  no_heat=pair(a,b,[i for i in range(n) if i%6!=2]),
                  neither=pair(a,b,neither) if neither else None,
                  family_interval_pp=family_interval(net,n))
    return result,d

def retention(rows,name):
    b,e,z=[rows[k]['wins'] for k in ['B',name+'2',name+'6']]
    old=[i for i in range(len(b)) if i%6 in (0,1)]
    new=[i for i in range(len(b)) if i%6>=2]
    acquired=[i for i in old if not b[i] and e[i]]
    return dict(early_old=pair(e,b,old),kept_old=pair(z,e,old),end_old=pair(z,b,old),
                new_before=pair(e,b,new),new_learning=pair(z,e,new),end_new=pair(z,b,new),
                acquired=len(acquired),acquired_lost=sum(not z[i] for i in acquired))

def section(raw,prev,priors,include_first):
    n=84 if include_first else 60
    by={}
    repeats=[]
    contrasts={'C-U':('C6','U6'),'C-B':('C6','B'),'U-B':('U6','B')}
    directions={k:[] for k in contrasts}
    for seed,prior in priors.items():
        rows={'B':sample(base(prior),84-n)}
        for name in ('U','C'):
            for j in raw['stages']:
                k=f'{j}.{seed}'
                r=raw['arms'][name][k]
                pre=prev['arms'][name]['tests'][k]
                rows[name+str(j)]={key:(pre[key] if include_first else [])+r[key] for key in ('wins','fallback')}
        result={'counts':{},'paired':{}}
        for name,row in rows.items():
            v=row['wins']
            assert len(v)==len(row['fallback'])==n and all(x in (0,1) for x in v)
            result['counts'][name]=dict(success=sum(v),pct=round(100*sum(v)/n,3),
                families=[sum(v[i::6]) for i in range(6)],any_fallback=sum(x>0 for x in row['fallback']))
        for label,(left,right) in contrasts.items():
            p,d=effect(rows,left,right)
            result['paired'][label]=p
            directions[label].append(d)
        if 2 in raw['stages']:
            result['retention']={name:retention(rows,name) for name in ('C','U')}
        by[str(seed)]=result
        repeats.append(rows)
    total={}
    for label,(x,y) in directions.items():
        both=Counter(zip(x,y,strict=True))
        net=[sum(x[i::6])+sum(y[i::6]) for i in range(6)]
        excl=[round(100*(sum(net)-a)/(2*(n-n//6)),3) for a in net]
        total[label]=dict(mean_pp=round(100*sum(net)/(2*n),3),same_gain=both[(1,1)],same_loss=both[(-1,-1)],
                     opposite=both[(1,-1)]+both[(-1,1)],net_family_per_run=[a/2 for a in net],
                     family_interval_pp=family_interval(net,2*n),exclude_family_pp=excl,no_heat_mean_pp=excl[2])
    gate=all(result['paired'][k]['left']>result['paired'][k]['right'] for result in by.values() for k in ('C-U','C-B'))
    # Descriptive check requested during evaluation: within-policy flips across fallback streams.
    changes={}
    for k in repeats[0]:
        first,last=[a[k] for a in repeats]
        d=pair(last['wins'],first['wins'],range(n))
        changed=[i for i in range(n) if first['wins'][i]!=last['wins'][i]]
        d.update(changed=len(changed),changed_with_fallback=sum(
                 bool(first['fallback'][i] or last['fallback'][i]) for i in changed))
        changes[k]=d
    return dict(n=n,streams=by,overall=total,between_streams=changes,positive_both=gate,
                positive_without_heat=total['C-U']['no_heat_mean_pp']>0)

def compute(raw):
    prior={k:read(ROOT.parent/f'phase{p}/recorded/summary.json') for k,p in [(3128800,'312b'),(3129800,'312c')]}
    prev=read(ROOT.parent/'phase315/recorded/summary.json')
    return {k:section(raw,prev,prior,include) for k,include in [('additional',False),('all',True)]}

if __name__=='__main__':
    result=compute(read(ROOT/'recorded/summary.json'))
    (ROOT/'recorded/comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({k:v['overall']['C-U'] for k,v in result.items()})
