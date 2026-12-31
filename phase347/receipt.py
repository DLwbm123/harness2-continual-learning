"""Count valid transitions while holding a target before the first missed or successful placement.
Training rollouts only. A fallback anywhere before the first placement censors that episode.
"""
from collections import Counter
import json
from pathlib import Path
def single(ep):
    goal=ep['goal'].strip().rstrip(' .!').split()
    target=goal[goal.index('two')+1],goal[-1]
    held=None;first=None
    picked=None
    for t,step in enumerate(ep['steps']):
        if not step['valid']:return dict(censored=1,picked=int(picked is not None),first=first,placed=None,step=None)
        words=step['act'].split()
        if words[0]=='take':
            held=tuple(words[1:3])
            if held[0]==target[0] and picked is None:picked=t
        if words[0]=='go' and held and held[0]==target[0] and first is None:
            first=int(words[-2]==target[1])
        if words[0] in ('move','put'):
            if held and held[0]==target[0]:
                return dict(censored=0,picked=1,first=first,placed=int(words[-2]==target[1]),step=t+1)
            held=None
    return dict(censored=0,picked=int(picked is not None),first=first,placed=None,step=None)

def describe(root,paths):
    def read(p):return json.loads(Path(p).read_text())
    shared={v['q'] for v in read(root/'cases.json') if not v['new']}
    added={v['q'] for v in read(root/'cases.json') if v['new']}
    groups={'both':shared,'extra':added,'rest':set(range(9))-shared-added}
    result={}
    def summary(ys):
        return dict(n=len(ys),censored=sum(y['censored'] for y in ys),picked=sum(y['picked'] for y in ys),
                   towards=sum(y['first']==1 for y in ys),elsewhere=sum(y['first']==0 for y in ys),
                   right=sum(y['placed']==1 for y in ys),wrong=sum(y['placed']==0 for y in ys))
    for k,items in paths.items():
        records=[v for path in items for v in read(path)]
        result[k]={name:summary([single(v) for v in records if v['q'] in qs])for name,qs in groups.items()}
    return result

def cohort(root):
    import sys
    sys.path.insert(0,str(root.parent/'trial345'))
    from chain import row
    src=root.parent/'trial346'
    paths={tag:[(root if tag=='I' else root.parent/'trial344')/'output'/('group'+tag+str(j)+'.json')for j in range(1,5)]for tag in 'RCI'}
    info=describe(src,paths)
    shared={v['q'] for v in json.loads((src/'cases.json').read_text()) if not v['new']}
    added={v['q'] for v in json.loads((src/'cases.json').read_text()) if v['new']}
    for tag,files in paths.items():
        raw=[row(x) for f in files for x in json.loads(f.read_text())]
        assert len(raw)==144
        for name,qs in [('both',shared),('extra',added),('rest',set(range(9))-shared-added)]:
            rows=[v for v in raw if v['q'] in qs]
            assert info[tag][name]['n']==len(rows)
            info[tag][name].update(full=sum(x['v']==1 for x in rows),
                 strict=sum(v['strict'] for v in rows),clean=sum(v['clean'] for v in rows),
                 observed=sum(v['first_view'] for v in rows),mean_v=sum(v['v'] for v in rows)/len(rows))
    return info
if __name__=='__main__':print(json.dumps(cohort(Path('.').resolve())))