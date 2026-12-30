"""Estimate exploration utility on old training tasks. No retrieval at inference."""
from io328 import *
from options import graph,_rooms
from advice import _track,_GOAL,_TAKE
import random

def fit():
    source=Path('../trial328')
    excluded={int(x.split('/')[0].rsplit('-',1)[1]) for x in read('parts.json')['dev']}
    rooms=_rooms(source,3)
    history={}
    for f in range(4):
        files=[source/'output'/f'x{f}.json']
        if f:files.extend(Path('../trial329/output')/f'{a}{f}.json' for a in 'UH')
        for file in files:
            for e in read(file):
                q=e['q']
                r=rooms[f][q]
                if r in excluded:continue
                for name,obs in graph(e).items():
                    history.setdefault((r,f,q,name),set()).update(obs)
    assert history and not excluded.intersection(k[0] for k in history)
    mean=sum(len(v) for v in history.values())/len(history)
    vals={}
    for k,v in history.items():vals.setdefault(k[-1].split()[0],[]).append(len(v))
    weights={k:(sum(v)+2*mean)/(len(v)+2) for k,v in vals.items()}
    save('utility.json',dict(mean=mean,weights=weights))
    return dict(trials=len(history),rooms=len({k[0] for k in history}),parents=len({k[1:3] for k in history}),
                types=len(vals),excluded=len(excluded))

def offer(s,weights,seed):
    menu=s['menu']
    loc,placed,held,_,here,seen,closed=_track(s['steps'],menu)
    if held:return '',''
    g=_GOAL.fullmatch(s['goal'].lower())
    assert g
    obj,dest=g[1],g[2]
    done={k for k,v in placed.items() if k.startswith(obj+' ') and v.startswith(dest+' ')}
    if len(done)>=2:return '',''
    remaining={k:p for k,p in loc.items() if k.startswith(obj+' ') and k not in done}
    for a in menu:
        m=_TAKE.fullmatch(a)
        if m and m[1] in remaining:return a,'visible'
    for p in remaining.values():
        if 'open '+p in menu:return 'open '+p,'known'
        if p!=here and 'go to '+p in menu:return 'go to '+p,'known'
    if here in closed and 'open '+here in menu:return 'open '+here,'open'
    for a in menu:
        if a.startswith('open ') and a[5:] in closed:return a,'open'
    opts=[a for a in menu if a.startswith('go to ') and a[6:]!=here and a[6:] not in seen]
    if not opts:return '',''
    random.Random(seed).shuffle(opts)
    if weights:opts.sort(key=lambda a:weights['weights'].get(a.split()[2],weights['mean']),reverse=True)
    return opts[0],'unseen'
