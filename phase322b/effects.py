"""An action predicts changes to a public menu. Goal matching happens at query time."""
from collections import defaultdict
from statistics import mean
from math import fsum
from observations import parse
from select_action import initial,apply,opportunity

def key(action):
    return ' '.join(x for x in action.split() if not x.isdigit())

def observations(scene,room,path):
    """Each layout supplies its own bundle of observations, not a vote per rollout."""
    seen=set()
    for t in range(15):
        if t not in path or t+1 not in path:break
        row=path[t]
        if t==0:s=initial(row['words'])
        a=row['act']
        after=apply(s,a)
        prev=set(row['menu'])
        novel=tuple(sorted(set(path[t+1]['menu'])-prev))
        item=(scene,room,key(a),a.split()[0],bool(s['held']),after['held'],novel)
        if item not in seen:
            seen.add(item)
            yield item
        s=after

def harvest(rows,scenes,tok):
    by_traj=defaultdict(dict)
    for r in rows:
        a=parse(r,tok)
        assert not a['hint']
        by_traj[r['i']][r['t']]=a
    found=set()
    for i,path in by_traj.items():
        src=scenes[i//4]
        room=src.split('/')[0].split('-')[-1]
        found.update(observations(src,room,path))
    return sorted(found,key=repr)

def template(held,novel):
    """Actual menu additions only. Turn the old carried entity into a free slot."""
    output=set()
    for c in novel:
        a=c.lower().split()
        if len(a)<3:continue
        if a[0]=='take':output.add(('take',a[1]))
        elif a[0]=='use':output.add(('use',a[1]))
        elif held and ' '.join(a[1:3])==held:
            output.add((a[0],a[-2] if a[0] in ('put','move') else None))
    return frozenset(output)

def value(s,events,vocab):
    """Availability under the query, including a uniform prior for a never seen item type."""
    words=s['words']
    held=s['held']
    if not held:
        if len(s['taken'])>=1+int('two' in words):return 0.
        visible={n for v,n in events if v=='take'}
        if words & vocab:return float(bool(words & visible))
        return len(visible)/(len(vocab)+1.)
    items=[]
    for verb,n in events:
        if verb=='take':continue
        if verb=='use':items.append('use '+n+' 1')
        elif verb in ('put','move'):items.append(verb+' '+held+' to '+n+' 1')
        else:items.append(verb+' '+held)
    return float(bool(items) and opportunity(s,items))

class Effects:
    def __init__(self):
        self.bins=defaultdict(set)
        self.vocab=set()

    def add(self,observed):
        for scene,room,c,v,h,held,novel in observed:
            events=template(held,novel)
            self.vocab.update(n for act,n in events if act=='take')
            self.bins[h,bool(held)].add((room,c,v,events,scene))

    def scores(self,state,history,menu):
        # Do not let repeated trajectories or many queries in one layout dominate the estimate.
        h=bool(state['held'])
        prior=defaultdict(lambda:defaultdict(list))
        local=defaultdict(lambda:defaultdict(list))
        cache={}
        for room,c,v,events,_ in self.bins.get((h,h),()):
            if events not in cache:cache[events]=value(state,events,self.vocab)
            q=cache[events]
            prior[v][room].append(q)
            local[c][room].append(q)
        def shrink(group,offset=0.):
            return (fsum(mean(block) for block in group.values())+offset)/(1+len(group))
        byverb={v:shrink(group) for v,group in prior.items()}
        visits=set()
        replay=initial(state['words'])
        def context(s):
            return (s['held'],len(s['taken']),len(s['changed']),len(s['placed']))
        for prev in history:
            if context(replay)==context(state):visits.add(prev)
            replay=apply(replay,prev)
        assert context(replay)==context(state)
        result={}
        for cmd in menu:
            v=cmd.split()[0]
            if cmd in visits or bool(apply(state,cmd)['held'])!=h:
                result[cmd]=0.
            else:
                result[cmd]=shrink(local.get(key(cmd),{}),byverb.get(v,0.))
            assert 0.<=result[cmd]<=1.
        return result

class Calibration:
    """A correction to a counterfactual margin. Audit tasks never contribute."""
    def __init__(self):
        self.tally=defaultdict(lambda:defaultdict(list))

    def adjusted(self,arm,group,margin):
        bucket=self.tally.get((arm,tuple(group)),{})
        correction=fsum(mean(x) for x in bucket.values())/(1+len(bucket))
        return margin+correction

    def add(self,rows):
        for r in rows:
            assert r['role']=='A'
            for arm in 'ESKL':
                x=r['policy'][arm]
                if x==0:continue
                effect=r['o'][x]-r['o'][0]
                err=effect-r['margin'][arm]
                self.tally[arm,tuple(r['group'])][r['room']].append(err)

def select(scores,original,shuffled):
    high=max(scores.values())
    if scores[original]>=high-1.e-12:return original
    return next(c for c in shuffled if scores[c]>=high-1.e-12)
