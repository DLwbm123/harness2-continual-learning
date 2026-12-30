"""Stage one stores candidate traces. Stage two tests them on the original goal.
No native environment outcomes are read here.
"""
from io328 import *
from ledger import progress
from collections import Counter

def select():
    rows={}
    for block in (0,1):
        for x in read(Path('../trial342')/out(str(block)+'all')):
            if x['arm'] not in ('N','H'):continue
            assert x['block']==block and x['q'] in range(9)
            key=(block,x['q'],x['arm'],x['rep'])
            assert key not in rows
            rows[key]=x
    assert len(rows)==180
    ids=read('train.json')
    accepted={}
    counts={}
    for name in ('C','M'):
        seen=set()
        current=[]
        for key,r in rows.items():
            b,q,arm,i=key
            if name=='C' and arm!='N':continue
            if name=='M' and arm=='N' and i<2:continue
            seen.add(key)
            if r['fallback']:continue
            st=r['steps']
            end=progress(st,r['word'],r['destination'])
            if not end['strict']:continue
            assert end['value']==1 and r['vals'][-1]==1
            if arm=='H':
                n=rows[b,q,'N',i]
                c=r['cut']
                if r['vals'][-1]<=n['vals'][-1] or r['vals'][-1]<=r['vals'][c]:continue
            places=[t for t in range(1,len(st)+1)
                    if progress(st[:t],r['word'],r['destination'])['placed_now']]
            assert len(places)>=2 and 0<places[0]<len(st)
            clean=[{k:a[k] for k in ('act','obs','menu','after','valid')} for a in st]
            current.append(r)
            signature=(q,tuple(z['act'] for z in st))
            if signature not in accepted:
                accepted[signature]=dict(q=q,goal=r['goal'],path=clean,split=places[0],members=[])
            v=accepted[signature]
            assert v['path']==clean and v['goal']==r['goal']
            if name not in v['members']:v['members'].append(name)
        assert len(seen)==144
        keep=[t for t in accepted.values() if name in t['members']]
        parents=sorted({e['q'] for e in keep})
        counts[name]=dict(total=len(seen),qualify=len(current),paths=len(keep),
             guided=sum(e['arm']=='H' for e in current),
             by_parent={str(q):sum(v['q']==q for v in keep) for q in parents},
             layouts=len({ids[q].split('/')[0].rsplit('-',1)[1] for q in parents}))
    assert counts['M']['guided']==12 and counts['C']['qualify']==8
    return [accepted[k] for k in sorted(accepted)],counts

def heldout():
    assert Path('sealed').is_file()
    ids={'A':read('../trial339/panel.json'),'E':read('../trial331/parts.json')['dev']}
    assert len(ids['E'])==9 and len(ids['A'])==10
    train=read('train.json')
    unique=[t.split('/')[0] for t in train+ids['A']+ids['E']]
    assert len(set(unique))==len(unique)==28
    def room(t):return t.split('/')[0].rsplit('-',1)[-1]
    assert not set(map(room,ids['E'])).intersection(map(room,train))
    return [dict(panel=tag,id=t,q=j,rep=k,idx=i*10+j)
            for i,(tag,seq) in enumerate(ids.items()) for j,t in enumerate(seq) for k in range(3)]

ARMS=['r3','n4','C0','M0','R4','C4','M4']
def net_for(branch,round_num):
    assert branch in ('R','C','M') and 0<=round_num<=4
    return 'n4' if branch=='R' and round_num==0 else branch+str(round_num)
