"""Scope from *earlier* public transitions only. No access to environments or scores from B."""
from collections import defaultdict
from copy import deepcopy
from fractions import Fraction
from random import Random
from forecast import History,labels
from observations import parse
from select_action import apply,initial,opportunity,prefer

RAW='UESK'
ALL=('U','E','S','K','PE','PS','PK')

class Scope:
    def __init__(self):
        self.means=defaultdict(list)

    def decide(self,key):
        xs=self.means.get(key,())
        total=sum(xs)
        if total>0 and sum(v>0 for v in xs)>=2:return 1
        if total<0 and sum(v<0 for v in xs)>=2:return -1
        return 0

    def update(self,rows):
        diff=defaultdict(list)
        for r in rows:
            assert r['role']=='A'
            for x in RAW[1:]:
                u,k=r['policy']['U'],r['policy'][x]
                if u!=k:
                    diff[(r['scene'],x,r['cell'])].append(r['o'][k]-r['o'][u])
        for (s,x,c),seq in sorted(diff.items()):
            self.means[x,c].append(Fraction(sum(seq),len(seq)))

class Table:
    def __init__(self):
        self.current=History()
        self.static=None
        self.last=None
        self.scope=Scope()
        self.stage=0

    def commit(self,j,groups,feedback,tok):
        assert self.stage==j and all(r['stage']==j and r['role']=='A' for r in feedback)
        self.last=deepcopy(self.current)
        for rows in groups:
            self.current.update([(x,y) for _,_,_,x,y in labels(rows,tok)])
        if j==0:self.static=deepcopy(self.current)
        self.scope.update(feedback)
        self.stage+=1

    def choose(self,menu,history,state,original,seed):
        assert self.static is not None and self.stage>0
        pool=sorted(menu)
        Random(seed).shuffle(pool)
        tried=set(history)
        def best(h):return prefer(h,2,pool,state['words'],tried,original)
        e=next((a for a in pool if a.startswith('go to ') and a not in tried),original)
        cmds={'U':original,'E':e,'S':best(self.static),'K':best(self.current)}
        if self.stage==1:assert cmds['S']==cmds['K']
        cell=2*int(state['held'] is not None)+int(original in tried)
        verdict={x:self.scope.decide((x,cell)) for x in RAW[1:]}
        unique=tuple(dict.fromkeys(cmds.values()))
        policy={x:unique.index(a) for x,a in cmds.items()}
        for x in RAW[1:]:
            policy['P'+x]=policy[x] if verdict[x]>0 else policy['U']
        assert policy['U']==0 and set(policy)==set(ALL)
        return unique,policy,cell,verdict,int(self.stage>=2 and cmds['K']!=best(self.last))

def nominate(table,records,items,tok,role,j,side):
    """Use full observed pre-action histories. Do not cross an unparseable action."""
    assert table.stage==j and role in ('A','B') and len(items)==2
    trajectories={i:{} for i in range(8)}
    for row in records:
        a=parse(row,tok)
        assert not a['hint']
        a['prompt']=tok.decode(row['ids'][:row['start']],skip_special_tokens=False)
        assert row['t'] not in trajectories[row['i']]
        trajectories[row['i']][row['t']]=a
    scenes=[]
    for q in range(2):
        scene=4*j+2*side+q if role=='A' else 4*(j-2)+2*side+q
        used=set()
        cases=[]
        for i in range(4*q,4*q+4):
            path=trajectories[i]
            history=[]
            menus=[]
            prompts=[]
            for t in range(13):
                if t not in path:break
                a=path[t]
                menu=a['menu']
                if t==0:state=initial(a['words'])
                menus.append(menu)
                prompts.append(a['prompt'])
                assert state['words']==a['words']
                h=tuple(history)
                if h not in used and len(menu)>=2 and not opportunity(state,menu):
                    seed=32250000+(scene+24*int(role=='B'))*128+i*16+t
                    cmds,policy,cell,verdict,recent=table.choose(menu,h,state,a['act'],seed)
                    assert all(k in menu for k in cmds) and cmds[0]==a['act']
                    rec=dict(role=role,stage=j,scene=scene,idx=len(cases),turn=t,
                             policy=policy,cell=cell,verdict=verdict,recent=recent,
                             count=len(cmds),sample=-1)
                    cases.append(dict(rec=rec,commands=cmds,state=state,menus=tuple(menus),
                                      source=items[q],history=h,prompts=tuple(prompts)))
                used.add(h)
                nxt=apply(state,a['act'])
                assert abs(nxt['value']-state['value']-a['gain'])<1.e-8
                history.append(a['act'])
                state=nxt
        if role=='B':
            pick=Random(32242+scene).sample(range(len(cases)),min(8,len(cases)))
            for rank,n in enumerate(sorted(pick)):cases[n]['rec']['sample']=rank
        scenes.extend(cases)
    return scenes

def actions(rows,opps):
    result=[]
    for c,os in zip(rows,opps,strict=True):
        assert len(os)==len(c['commands']) and set(os)<={0,1}
        result.append(dict(c['rec'],o=os))
    return result
