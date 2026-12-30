"""Build state-matched forks using receipts only. Never inspect future scores."""
from io328 import *
from collections import Counter
from advice import _track,_GOAL

def classify(prefix,obj,dst):
    _,placed,held,*_=_track(prefix,prefix[-1]['after'])
    delivered={k for k,p in placed.items() if k.startswith(obj+' ') and p.startswith(dst+' ')}
    is_target=held.startswith(obj+' ')
    if not delivered and is_target:
        if prefix[-1]['act'].startswith('take '+obj+' ') and not any(
                x['act'].startswith('take '+obj+' ') for x in prefix[:-1]):
            return 'F'
    if len(delivered)==1:
        if not held:return 'P'
        if is_target and held not in delivered:return 'L'

def extract(train):
    # No selection using the return after a fork, total path length or termination.
    keep={}
    rooms=[t.split('/')[0].rsplit('-',1)[-1] for t in train]
    for block in (0,1):
        rows=read(Path('../trial342')/out(str(block)+'all'))
        assert len(rows)==162
        for v in rows:
            assert v['block']==block
            q=v['q']
            target=_GOAL.fullmatch(v['goal'].lower())
            assert target and (target[1],target[2])==(v['word'],v['destination'])
            assert q in range(9)
            meta=dict(q=q,layout=rooms.index(rooms[q]),goal=v['goal'],word=v['word'],dst=v['destination'])
            assert (q,'S') not in keep or keep[q,'S'][1]['goal']==v['goal']
            keep[q,'S']=((),dict(**meta,kind='S',prefix=[],source='start'))
            path=[]
            for a in v['steps']:
                if not a['valid'] or not a['after']:break
                assert a['act'] in a['menu'] and a['obs']
                path.append({k:a[k] for k in ('menu','act','obs','after','valid')})
                kind=classify(path,meta['word'],meta['dst'])
                if not kind:continue
                rank=(int(v['arm']!='N'),len(path),block,v['rep'],v['arm'])
                if (q,kind) in keep and keep[q,kind][0]<=rank:continue
                keep[q,kind]=(rank,dict(**meta,kind=kind,prefix=path.copy(),source=v['arm']))
    states=[value[1] for k,value in sorted(keep.items(),key=lambda p:(p[0][0],'SFPL'.index(p[0][1])))]
    for i,row in enumerate(states):row['key']=i
    assert 9<=len(states)<=36 and sum(s['kind']=='S' for s in states)==9
    for kind in 'SFPL':
        print(kind,dict(Counter(s['source'] for s in states if s['kind']==kind)))
    return states

def batches(states):
    # Four seeds per state. Keep the batches balanced under the 96-sequence cap.
    n=(len(states)+23)//24
    return [states[i::n] for i in range(n)]
