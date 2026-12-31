from collections import Counter
from pathlib import Path
import json,re

def actions(ep):
    # Count positive gains in the target-object chain. Only process feedback.
    g=set(re.findall(r'[a-z0-9]+',ep['goal'].lower()))
    output=Counter()
    changes=set()
    current=None
    first=None
    for s in ep['steps']:
        if not s['valid']:
            output['stop']=1;break
        a=s['act'].split()
        if not output['held'] and any(c.startswith('take ') and c.split()[1] in g for c in s['menu']):output['seen']=1
        if current and first is None:first=a[0]
        if len(a)<3:continue
        obj=tuple(a[1:3])
        if a[0]=='take':
            current=obj if a[1]in g else None
            if current:output['held']=1
        if current and a[0]in {'clean','heat','cool'} and current==obj:
            if s['gain']>0:
                output['processed']=1
                changes.add(current)
        if current and a[0]in {'put','move'} and obj==current:
            if ep['f'] in (1,2,3) and obj not in changes:
                output['premature']=1
                if a[-2]in g:output['premature_target']=1
            if s['gain']>0:output['placed']=1
            current=None
    output['first_walk']=int(first=='go')
    output['success']=int(ep['reward']==1 and not ep['fallback'])
    return output

def panel(root,names):
    z={}
    for k in names:
        f=root/'output'/('old'+k+'.json')
        if not f.is_file():continue
        raw=json.loads(f.read_text())
        z[k]=[]
        for t in range(4):
            selected=[v for v in raw if v['f']==t]
            totals=sum((actions(v)for v in selected),start=Counter())
            z[k].append(dict(n=len(selected),**{q:totals[q] for q in ['seen','held','processed','placed','premature','premature_target','stop','first_walk','success']}))
    return z
if __name__=='__main__':print(json.dumps(panel(Path('.').resolve(),('n4','Y','U','B'))))
