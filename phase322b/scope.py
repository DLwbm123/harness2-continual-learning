"""Cross-task goal relabeling and correction of predicted treatment effects."""
from collections import defaultdict
from copy import deepcopy
from random import Random
from effects import Calibration,Effects,select,harvest
from forecast import History,labels
from select_action import prefer
from decide import Scope,nominate as proposals

NAMES=('U','E','S','K','PE','PS','PK','L','OL','OK','PL','F')

class Table:
    def __init__(self,split):
        self.split=split
        self.stage=0
        self.memory=Effects()
        self.fixed=None
        self.previous=None
        self.legacy=History()
        self.anchor=None
        self.calibration=Calibration()
        self.gate=Scope()
        self.oldgate=Scope()

    def commit(self,j,groups,feedback,tok):
        assert self.stage==j and len(groups)==2
        assert all(r['stage']==j and r['role']=='A' for r in feedback)
        self.previous=deepcopy(self.memory)
        for side,rows in enumerate(groups):
            self.memory.add(harvest(rows,self.split['A'][j][side*2:side*2+2],tok))
            self.legacy.update([(x,y) for _,_,_,x,y in labels(rows,tok)])
        if not j:
            self.fixed=deepcopy(self.memory)
            self.anchor=deepcopy(self.legacy)
        self.calibration.add(feedback)
        self.gate.update(feedback)
        self.oldgate.update([dict(r,policy=dict(r['policy'],K=r['policy']['L'])) for r in feedback])
        self.stage+=1

    def choose(self,menu,history,state,original,seed):
        pool=sorted(menu)
        Random(seed).shuffle(pool)
        tried=set(history)
        held=int(state['held'] is not None)
        cell=2*held+int(original in tried)
        group=(original.split()[0],held)
        now=self.memory.scores(state,history,pool)
        then=self.fixed.scores(state,history,pool)
        cmd={'U':original,
             'E':next((a for a in pool if a.startswith('go to ') and a not in tried),original),
             'S':select(then,original,pool),'K':select(now,original,pool),
             'L':prefer(self.legacy,2,pool,state['words'],tried,original),
             'F':prefer(self.anchor,2,pool,state['words'],tried,original)}
        if self.stage==1:assert cmd['K']==cmd['S'] and cmd['L']==cmd['F']
        unique=tuple(dict.fromkeys(cmd.values()))
        p={k:unique.index(v) for k,v in cmd.items()}
        margin={}
        verdict={}
        for x in 'ESKL':
            q=then if x=='S' else now
            margin[x]=q[cmd[x]]-q[original]
            m=self.calibration.adjusted(x,group,margin[x])
            verdict[x]=1 if m>1.e-12 else -1 if m< -1.e-12 else 0
            p['P'+x]=p[x] if verdict[x]>0 else 0
        p['OL']=p['L'] if self.oldgate.decide(('K',cell))>0 else 0
        p['OK']=p['K'] if self.gate.decide(('K',cell))>0 else 0
        assert p['U']==0 and set(p)==set(NAMES)
        changed=int(self.stage>=2 and select(self.previous.scores(state,history,pool),original,pool)!=cmd['K'])
        extra=dict(group=list(group),margin=margin,verdict=verdict,
                   top=sum(q>=now[cmd['K']]-1.e-12 for q in now.values()),zero=int(now[cmd['K']]<=1.e-12))
        return unique,p,cell,extra,changed

def stratify(rows,scene):
    """Choose before seeing either arm's outcome. Sample a minimum of 6 in each nonempty stratum if possible."""
    strata=[[],[]]
    for i,r in enumerate(rows):
        p=r['policy']
        strata[int(p['PS']!=p['PK'])].append(i)
    n=len(rows)
    take1=min(len(strata[1]),max(6,min(12,n)-len(strata[0])))
    take0=min(12,n)-take1
    rng=Random(32262+scene)
    chosen=sorted(rng.sample(strata[1],take1)+rng.sample(strata[0],take0))
    assert len(chosen)==min(12,n)
    return chosen

def nominate(table,records,items,tok,role,j,side):
    cases=proposals(table,records,items,tok,role,j,side)
    by_scene=defaultdict(list)
    for c in cases:
        r=c['rec']
        extra=r.pop('verdict')
        r.update(extra)
        r['room']=int(c['source'].split('/')[0].split('-')[-1])
        r['sample']=-1
        by_scene[r['scene']].append(r)
    if role=='B':
        for scene,rows in by_scene.items():
            for rank,i in enumerate(stratify(rows,scene)):rows[i]['sample']=rank
    return cases
