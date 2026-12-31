"""Observed decisions and menu-based progress, with no environment scores."""
from collections import Counter,defaultdict
from statistics import mean
from random import Random

HORIZON=6
SOURCES=(('R',344),('C',344),('I',347),('G',351))
def credit(goal,actions):
    w=goal.rstrip(' .!').split()
    obj,dst=w[w.index('two')+1],w[-1]
    held=None;done={}
    for cmd in actions:
        a=cmd.split()
        if a[0]=='take':
            held=tuple(a[1:3])
            done.pop(held,None)
        if a[0]in ('move','put'):
            if held and tuple(a[1:3])==held and held[0]==obj and a[-2]==dst:
                done[held]=tuple(a[-2:])
            held=None
    n=min(2,max(Counter(done.values()).values(),default=0))
    return 2*n+int(bool(held and n<2 and held[0]==obj))

def delta(goal,hist,post,failed):
    # Match six steps in both branches. A parse failure cannot earn positive credit.
    gain=credit(goal,list(hist)+list(post))-credit(goal,hist)
    return min(0,gain)if failed else gain

def histrow(y):
    return {k:y[k]for k in ('act','valid','menu','obs','after')}

def source():
    from io328 import Path,read,out
    for k,i in SOURCES:
        base=Path('..')/('trial'+str(i))
        assert (base/'guard.exit').read_text().strip()=='0'
        for j in range(1,5):
            items=read(base/out('group'+k+str(j)))
            assert len(items)==36
            for e in items:
                assert e['f']==4 and not e['trigger']and not any(z['m']for z in e['rows'])
                yield k,j,e

def harvest(items):
    origins={};bank=defaultdict(lambda:defaultdict(list));count=Counter()
    for k,step,e in items:
        count[k]+=1
        if e['unaligned']:continue
        q=e['q'];goal=e['goal'];seq=e['steps'];history=[]
        for t,y in enumerate(seq):
            if not y['valid'] or t+HORIZON>16:break
            key=q,tuple(history)
            if key not in origins:origins[key]=e,t
            piece=seq[t:t+HORIZON];selected=[]
            for move in piece:
                if not move['valid']:break
                selected.append(move['act'])
            score=delta(goal,history,selected,len(selected)<len(piece))
            assert selected and selected[0]==y['act'] in y['menu']
            bank[key][y['act']].append((score,k,step,e,t))
            history.append(y['act'])
    assert count=={k:144 for k,_ in SOURCES}
    cases=[]
    for key,actions in sorted(bank.items()):
        if len(actions)<2:continue
        q,hist=key
        e,t=origins[key]
        level=credit(e['goal'],hist)
        if level==4:continue
        stats={a:mean(r[0]for r in records)for a,records in actions.items()}
        order=sorted(stats,key=lambda a:(stats[a],a))
        left,right=order[-1],order[0]
        if stats[left]-stats[right]<.5:continue
        prefix=[histrow(v)for v in e['steps'][:t]];menu=e['steps'][t]['menu']
        for record in actions.values():
            for _,_,_,z,j in record:
                assert z['goal']==e['goal'] and j==t and menu==z['steps'][j]['menu']
                assert prefix==[histrow(v)for v in z['steps'][:j]]
        assert len(hist)==t and left in menu and right in menu
        cases.append(dict(q=q,stage=level,prefix=prefix,menu=menu,goal=e['goal'],
            choices=[left,right],logged=[stats[left],stats[right]],
            support=[len(actions[a])for a in (left,right)],
            origins=[sorted(set(z[1]for z in actions[a]))for a in (left,right)]))
    return cases

def select(cases):
    rng=Random(35411);pool=defaultdict(list)
    for row in cases:pool[row['q'],row['stage']].append(row)
    for g in pool.values():rng.shuffle(g)
    chosen=[]
    for q in range(9):
        cells=sorted(k for k in pool if k[0]==q)
        for _ in range(8):
            if not cells:break
            s=cells.pop(0)
            chosen.append(pool[s].pop())
            if pool[s]:cells.append(s)
    return [dict(idx=i,**s)for i,s in enumerate(chosen)]
