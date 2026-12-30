"""Training-only failure decomposition. Never used to pick an evaluation checkpoint."""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
import json

def row(r):
    goal=r['goal'].lower().strip()
    assert 'two ' in goal
    word=goal.split('two ',1)[1].split()[0]
    target=goal.rstrip('.!').split()[-1]
    held=None
    delivered={}
    visited=set()
    taken=set()
    milestone={}
    repeats=0
    step_after=None
    counts=Counter()
    def log(k,t):
        if k not in milestone:milestone[k]=t
    def match(cmd):
        return cmd.startswith('take '+word+' ') and tuple(cmd.split()[1:3]) not in taken
    for j,x in enumerate(r['steps'],1):
        cmd=x['act'];w=cmd.split()
        assert cmd in x['menu']
        available=any(match(c) for c in x['menu'])
        if available:
            log('first_view',j)
            if len(taken):log('new_view',j)
        if held and held[0]==word and not delivered:
            if step_after is None:
                step_after=int(w[0] in ('go','move','put','open') and w[-2]==target and x['valid'])
            if w[0]=='go' and w[-2]==target:log('walk_to_goal',j)
        if w[0]=='go':
            loc=tuple(w[-2:])
            repeats+=loc in visited and not taken
            visited.add(loc)
        if not x['valid']:
            counts['bad']+=1
            counts['bad_before']+=not bool(taken)
            counts['bad_holding']+=bool(held and held[0]==word)
        if len(w)<3:continue
        key=tuple(w[1:3])
        if w[0]=='take':
            held=key
            if key in delivered:log('undo',j)
            delivered.pop(key,None)
            if w[1]==word:
                taken.add(held)
                log('first_take',j)
                if len(taken)>=2:log('second_take',j)
        elif w[0] in ('move','put'):
            if w[1]==word and key==held:
                if w[-2]==target:
                    delivered[held]=tuple(w[-2:])
                    log('first_place',j)
                else:log('misplaced',j)
            held=None
    same=max(Counter(delivered.values()).values(),default=0)>=2
    assert r['fallback']==counts['bad']
    keys=('first_view','first_take','first_place','second_take','new_view','undo','walk_to_goal','misplaced')
    return dict(q=r['q'],r=r['rep'],v=r['reward'],**{k:int(k in milestone) for k in keys},
        first_take_at=milestone.get('first_take'),aligned=step_after,
        strict=int(same),clean=int(same and not counts['bad']),repeats=repeats,locations=len(visited),
        bad=counts['bad'],bad_before=counts['bad_before'],bad_holding=counts['bad_holding'])

def agg(rr):
    names='first_view first_take first_place second_take strict clean new_view undo walk_to_goal misplaced bad bad_before bad_holding repeats'.split()
    ts=[x['first_take_at'] for x in rr if x['first_take_at'] is not None]
    acts=[x['aligned'] for x in rr if x['aligned'] is not None]
    return dict(n=len(rr),value=mean(x['v'] for x in rr),
              **{k:sum(x[k] for x in rr) for k in names},
              aligned=[sum(acts),len(acts)],first_take_at=mean(ts) if ts else None)

def summarize(folder,n):
    selection=json.loads((folder/'selection.json').read_text())
    sets={k:set(map(int,v['by_parent'])) for k,v in selection.items()}
    assert sets['C']<=sets['M']
    sets={'common':sets['C'],'new':sets['M']-sets['C'],'out':set(range(9))-sets['M']}
    ans={}
    for arm in 'RCM':
        batches=[]
        for j in range(1,n+1):
            data=json.loads((folder/('group'+arm+str(j)+'.json')).read_text())
            assert len(data)==36
            batches.append([row(v) for v in data])
        rr=sum(batches,[])
        ans[arm]=dict(overall=agg(rr),by_cycle=[agg(v) for v in batches],
             coverage={k:agg([x for x in rr if x['q'] in qs]) for k,qs in sets.items()},
             questions=[agg([x for x in rr if x['q']==q]) for q in range(9)])
    return ans

def align(root,n):
    """Only compare to demonstrated paths. Deviating is not the same as being wrong."""
    def read(p):return json.loads((root/p).read_text())
    paths=[x for x in read('chosen.json') if 'M' in x['members']]
    ids=sorted({x['q'] for x in paths})
    allowed=defaultdict(set)
    side={}
    for item in paths:
        prefix=[]
        for i,st in enumerate(item['path']):
            key=item['q'],tuple(prefix)
            allowed[key].add(st['act'])
            assert side.setdefault(key,int(i>=item['split']))==int(i>=item['split'])
            prefix.append(st['act'])
    answer={}
    for a in 'RCM':
        g=defaultdict(list)
        for c in range(1,n+1):
            for ep in read('output/group'+a+str(c)+'.json'):
                q=ep['q']
                if q not in ids:continue
                prefix=[]
                code='end'
                where=None
                for j,st in enumerate(ep['steps']):
                    if not st['valid']:
                        code='fallback'
                        break
                    key=q,tuple(prefix)
                    if st['act'] not in allowed[key]:
                        code='different'
                        where=side[key]
                        break
                    prefix.append(st['act'])
                g[q].append((len(prefix),code,where,ep['fallback'],row(ep)['strict']))
        answer[a]={}
        for q,vals in g.items():
            distinct=[v for v in vals if v[1]=='different']
            clean=[v for v in distinct if not v[3]]
            answer[a][str(q)]=dict(n=len(vals),first=sum(v[0]>0 for v in vals),
                 invalid_first=sum(v[1]=='fallback' for v in vals),other=len(distinct),
                 before_delivery=sum(v[2]==0 for v in distinct),finished=sum(v[4] for v in distinct),
                 without_fallback=len(clean),clean_finished=sum(v[4] for v in clean),
                 depth={str(k):v for k,v in sorted(Counter(u[0] for u in distinct).items())})
    return answer

def report(root,n=4):
    return dict(coverage=summarize(root/'output',n),alignment=align(root,n))

if __name__=='__main__':
    print(json.dumps(report(Path('.'))))
