"""Extra diagnostics fixed before any branch scores. No role in the advance gate."""
from collections import Counter,defaultdict
from statistics import mean
from pathlib import Path
import json

def parts(desc,samples):
    _,_,ids,o,verdict=desc
    u,_,s,k,_,ps,pk=ids
    cmds=[ps,k if verdict[1]>0 else u,s if verdict[2]>0 else u,pk]
    if samples is None:
        r=[o[c] for c in cmds]
        cut=False
    else:
        end=min(samples[c][0] for c in cmds)
        cut=end<3
        r=[sum(w*samples[c][h+1] for h,w in enumerate([1.,.9,.81]) if h<end) for c in cmds]
    a,b,c,d=r
    content=.5*((b-a)+(d-c))
    scope=.5*((c-a)+(d-b))
    assert abs(content+scope-(d-a))<1.e-9
    return dict(content=content,scope=scope,total=d-a,joint_cut=float(cut),
                content_changed=float(k!=s),scope_changed=float((verdict[1]>0)!=(verdict[2]>0)),
                changed=float(pk!=ps))

def response(desc,samples):
    _,_,ids,o,verdict=desc
    u,k=ids[0],ids[3]
    if u==k:return None
    z=[]
    for a in samples:
        end=min(a[u][0],a[k][0])
        value=sum(w*(a[k][i+1]-a[u][i+1]) for i,w in enumerate((1.,.9,.81)) if i<end)
        z.append(int(value>1.e-10)-int(value< -1.e-10))
    return o[k]-o[u],z

def analyze(groups):
    seen=defaultdict(list)
    cells=defaultdict(Counter)
    repeat=defaultdict(Counter)
    for g in groups:
        for desc,n in g['hist']:
            c,_,ids,o,v=desc
            x=ids[3]
            key=(g['role'],c)
            cells[key]['n']+=n
            if x!=0:
                cells[key]['opposed']+=n
                cells[key][['unknown','support','protect'][v[2]]]+=n
                cells[key]['gain']+=(o[x]-o[0])*n
                if v[2]>0:cells[key]['used_gain']+=(o[x]-o[0])*n
        if g['role']!='B':continue
        for mode in ('one','three'):
            loc=[]
            if mode=='one':
                for d,n in g['hist']:loc.extend([parts(d,None)]*n)
            else:
                for d,samples in g['sampled']:
                    loc.extend([parts(d,a) for a in samples])
                    res=response(d,samples)
                    if res is None:continue
                    delta,z=res
                    repeat[delta]['n']+=1
                    repeat[delta]['both_better']+=int(min(z)>0)
                    repeat[delta]['both_worse']+=int(max(z)<0)
                    repeat[delta]['opposite']+=int(min(z)<0 and max(z)>0)
                    repeat[delta]['both_tied']+=int(z==[0,0])
            if loc:seen[mode].append({k:mean(p[k] for p in loc) for k in loc[0]})
    return dict(decomposition={key:{k:mean(p[k] for p in vals) for k in vals[0]} for key,vals in seen.items()},
                repeat={str(k):dict(v) for k,v in repeat.items()},cells={str(k)+str(j):dict(v) for (k,j),v in cells.items()})

if __name__=='__main__':
    root=Path(__file__).resolve().parent/'recorded'
    info=analyze(json.loads((root/'summary.json').read_text())['groups'])
    (root/'explanation.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print(info['decomposition'])
