"""A two-context rule with delayed, scene-balanced utility estimates."""
from math import fsum

CONTEXTS=('immediate','return')

class Repeats:
    def __init__(self):
        self.visits={}
        self.last=None
        self.spent=False

    def offer(self,menu,cmd,turn,horizon):
        if cmd is None or self.spent or turn>horizon-4:return
        menu=tuple(sorted(menu))
        assert cmd in menu
        tried=self.visits.get(menu,())
        if cmd in tried and len(tried)<len(menu):
            self.spent=True
            return 'immediate' if self.last==menu else 'return'

    def record(self,menu,cmd,gain,external):
        if external or gain>0:
            self.visits.clear()
            self.last=None
        else:
            self.last=tuple(sorted(menu))
            self.visits.setdefault(self.last,set()).add(cmd)

def review(spec,cmd):
    """Append only a statement about the visible history. All legal options remain."""
    note=(f' Your initial proposal, "{cmd}", has already been tried with this same set of '
          'available actions since the last recorded progress. Some options remain untried. '
          'Reconsider the next step. Keep the proposal if repeating it serves the goal.')
    return dict(spec,role=spec['role']+note)

def mean(xs):
    return fsum(xs)/len(xs) if xs else 0.

def empty():
    return {k:dict(n=0,total=0.) for k in ('all',*CONTEXTS)}

def estimate(table):
    common=table['all']
    mu=common['total']/max(common['n'],1)
    return {k:(table[k]['total']+mu)/(1+table[k]['n']) for k in CONTEXTS}

def switches(table,fixed):
    prior=estimate(table)
    return {k:bool(fixed or not table['all']['n'] or prior[k]>0.) for k in CONTEXTS}

def scenes(events):
    for scene in sorted({e['scene'] for e in events}):
        yield [e for e in events if e['scene']==scene]

def learn(table,events):
    """Update only after every action of a whole stage has been decided."""
    out={k:dict(x) for k,x in table.items()}
    for batch in scenes(events):
        for k,r in out.items():
            deltas=[e['delta'] for e in batch if k=='all' or e['context']==k]
            if deltas:
                r['total']+=mean(deltas)
                r['n']+=1
    return out

def contrast(left,right,i,start):
    """Left is unguided. Stop both returns before either exogenous action.
    A missing row after natural termination is an absorbing zero instead."""
    r=[0.,0.]
    cut=False
    steps=0
    for t in range(start,len(left)):
        pair=[left[t][i],right[t][i]]
        if all(a is None for a in pair):break
        if any(a is not None and a.get('row') is None for a in pair):
            cut=True
            break
        for j,a in enumerate(pair):
            if a is not None:r[j]+=.9**(t-start)*a['row']['gain']
        steps+=1
    assert all(0<=x<=1.+1e-8 for x in r)
    return dict(original=r[0],revised=r[1],delta=r[1]-r[0],censored=cut,steps=steps)

def verify(events,prior,fixed):
    enabled=switches(prior,fixed)
    for e in events:
        assert e['used']==enabled[e['context']]
        assert 0<=e['scene']<2 and 0<=e['turn']<=12
        assert abs(e['revised']-e['original']-e['delta'])<1.e-9
        if not e['changed']:assert e['delta']==0
        if not e['valid']:assert not e['changed']
    return dict(before=prior,values=estimate(prior),enabled=enabled,
                after=learn(prior,events))
