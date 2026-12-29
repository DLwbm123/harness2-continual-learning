"""Retrospective coverage on public training traces only. Missing locations stay unknown."""
import json,random,re
from pathlib import Path
from collections import defaultdict,Counter
from statistics import mean
from math import log
def load(k):return json.loads(Path(k).read_text())
def target(text):
    m=re.fullmatch(r'(?:put|clean|cool|heat) (?:a|an|some) (?:(?:clean|cool|hot|heated) )?(\w+) (?:and put it |)(?:in|on|in/on) .*',text.lower())
    if not m:raise ValueError('unknown public objective')
    return m[1]
def graph(episode):
    known={}
    edited=set()
    for step in episode['steps']:
        if not step['valid'] or step['after'] is None:break
        cmd=step['act'].split()
        if cmd[0] in ('move','put','take'):edited.add(' '.join(cmd[-2:]))
        if cmd[0] not in ('go','open','examine'):continue
        place=' '.join(cmd[-2:])
        if place in edited or place in known:continue
        if 'open '+place in step['after']:continue
        if not step['obs'] or place not in step['obs'].lower():continue
        known[place]={s.split()[1] for s in step['after'] if s.startswith('take ') and s.endswith(' from '+place)}
    return known
def corpus(folder):
    rooms={}
    data=[]
    for f in range(4):
        rows=load(folder/f'output/x{f}.json')
        for q,task in enumerate(load(folder/'split.json')['train'][f]):
            room=int(task.split('/')[0].split('-')[-1])
            eps=[e for e in rows if e['q']==q]
            assert len(eps)==4
            locations={}
            for ep in eps:
                for key,values in graph(ep).items():
                    locations.setdefault(key,set()).update(values)
            data.append((f,q,room,target(eps[0]['goal']),[a[6:] for a in eps[0]['steps'][0]['menu'] if a.startswith('go to ')],locations))
    return data

def rates(history,goal,room,stage):
    obs=defaultdict(list)
    for f,q,r,g,places,locations in history:
        if f>=stage or r==room:continue
        for k,v in locations.items():
            obs[k.split()[0]].append(v)
    sizes=[len(z) for values in obs.values() for z in values]
    general=mean(sizes) if sizes else 0
    def get(t):
        rows=obs[t]
        n=len(rows)
        density=(sum(len(z) for z in rows)+2*general)/(n+2)
        hits=sum(goal in v for v in rows)
        return log(1+density),hits/(n+2)
    return get

def assess(data):
    out=[]
    for f,q,r,g,locs,known in data:
        if not f:continue
        rate=rates(data,g,r,f)
        keys={loc:rate(loc.split()[0]) for loc in locs}
        verified={loc for loc,lst in known.items() if g in lst and loc in locs}
        values=[]
        for j in range(3):
            def priority(p):
                a,b=keys[p]
                return [0,a,a+4*b][j]
            vals=[]
            for trial in range(64):
                order=list(locs);random.Random(32871+trial).shuffle(order)
                order.sort(key=lambda p:-priority(p))
                vals.append(next((i+1 for i,p in enumerate(order) if p in verified),len(order)+1))
            values.append([round(mean(vals),2),sum(k<=4 for k in vals)/len(vals)])
        out.append(dict(f=f,q=q,seen=len(known),locations=len(locs),offered=bool(verified),est=values))
    return out
if __name__=='__main__':
    import sys
    results=assess(corpus(Path('.')))
    print(json.dumps(results))
