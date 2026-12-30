"""Training-only failure decomposition. Never used to pick an evaluation checkpoint."""
from collections import Counter
from statistics import mean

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
