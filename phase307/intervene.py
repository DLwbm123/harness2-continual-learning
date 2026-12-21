"""Run interventions before any attempt at reference evaluation."""
import json, math, time, torch
from types import SimpleNamespace
from experiment import Track, REC, OUT, rows, read, save, log, paired, event_file, interact
from probe import Probe
from choose import decide

ARMS=['A','B','C1','D1','E1','C2','D2','E2']

def public(record):
    # Strip trajectory and all scorer-only metadata. Arguments are reconstructed
    # from our own emitted calls, with success taken from public observations.
    obs=[json.loads(r['content']) for r in record['visible'] if r['role']=='tool']
    events=record['trajectory']['events']
    ids=[i['tool_call'] for i in events if i['action_type']=='tool_call']
    calls=[[c['tool_id'],c['arguments'],bool(o['success'])] for c,o in zip(ids,obs,strict=True)]
    return {k:record[k] for k in ['reason','visible']}|dict(calls=calls)

def clone(net,t,book,record,step):
    q=Track(t,book,100)
    for r in record['replies'][:step]:
        q.respond(net,SimpleNamespace(**r))
    assert q.reason is None and q.transcript==record['visible'][:len(q.transcript)]
    return q

def point(net,t,notes,ab):
    a,b=ab
    for j,(ra,rb) in enumerate(zip(a['replies'],b['replies'])):
        x,y=ra['token_ids'],rb['token_ids']
        if x==y:
            continue
        for k,(u,v) in enumerate(zip(x,y)):
            if u==v:
                continue
            prefix=x[:k]
            qa,qb=[clone(net,t,n,r,j) for n,r in zip(['',notes[t.k]],ab,strict=True)]
            assert qa.history==qb.history
            ids=[q.render(net)+prefix for q in [qa,qb]]
            assert ids[0][-1]==ids[1][-1] and k<net.cap
            return SimpleNamespace(turn=j,token=k,prefix=prefix,ids=ids,original=[u,v])
        return None
    return None

def capture(probe,pt):
    (ha,a),(hb,b)=map(probe.capture,pt.ids)
    pt.expected=[a,b]
    pt.hidden=[ha,hb]
    return hb-ha

def fit(probe,train,notes):
    ds=[]
    reproduces=0
    for t in train:
        if not 4<=t.j<8:
            continue
        pt=point(probe.net,t,notes,read(event_file('fit',t)))
        if pt is not None:
            ds.append(capture(probe,pt))
            reproduces+=int(pt.expected==pt.original)
    assert len(ds)>=2, 'not enough discovery pairs'
    x=torch.stack(ds).double()
    _,s,vh=torch.linalg.svd(x,full_matrices=False)
    assert s[1]>s[0]*1e-6
    v=vh[:2].float()
    assert torch.allclose(v@v.T,torch.eye(2),atol=1e-5)
    detail=dict(n=len(ds),matches=reproduces,energy=(s.square()/s.square().sum()).tolist())
    log('basis',n=len(ds),matches=reproduces,energy=detail['energy'][:2])
    return v,detail

def shifts(t,v,diff,part):
    scales=v@diff
    vecs=v*scales[:,None]
    rng=torch.Generator().manual_seed((4000 if part=='test' else 3000)+20*t.k+t.j)
    g=torch.randn(diff.shape,generator=rng)
    g=g-v.T@(v@g)
    g/=g.norm()
    assert float((v@g).abs().max())<1e-5
    z=torch.zeros_like(g)
    return {'A':z,'B':z,'C1':-vecs[0],'D1':vecs[0],'E1':g*vecs[0].norm(),
            'C2':-vecs[1],'D2':vecs[1],'E2':g*vecs[1].norm()}

def dest(part,t):
    return REC/f'patch-{part}-{t.tag}.json.gz'

def branch(probe,t,notes,v,part):
    net=probe.net
    ab=read(event_file(part,t))
    pt=point(net,t,notes,ab)
    if pt is None:
        arms={k:ab[int(k[0] in 'BC')] for k in ARMS}
        return arms,dict(hit=False),{}
    diff=capture(probe,pt)
    vec=shifts(t,v,diff,part)
    detail=dict(hit=True,turn=pt.turn,token=pt.token,norm=float(diff.norm()),
                recaptured=pt.original==pt.expected,still_split=pt.expected[0]!=pt.expected[1],
                stats={})
    pending={}
    complete={}
    for side,group in enumerate((['A','D1','E1','D2','E2'],['B','C1','C2'])):
        rs=probe.redirect(pt.ids[side],[vec[k] for k in group],net.cap-pt.token,pt.hidden[side])
        initial=int(rs[0][0].token_ids[0])
        ref=ab[side]['replies'][pt.turn]
        detail['stats'][group[0]]=dict()
        first=None
        for k,(r,d) in zip(group,rs,strict=True):
            ids=pt.prefix+list(map(int,r.token_ids))
            if first is None:
                first=ids
            d.update(changed_first=bool(int(r.token_ids[0])!=initial),
                     changed_output=ids!=first,changed_from_scan=ids!=ref['token_ids'],
                     initial_match=bool(initial==pt.expected[side]))
            detail['stats'][k]=d
            # Identical tokens, stop and prompt imply the same deterministic continuation.
            # Reuse only on that side. Changed trajectories receive independent environments.
            if ids==ref['token_ids'] and r.finish_reason==ref['finish_reason']:
                complete[k]=ab[side]
                continue
            q=clone(net,t,notes[t.k] if side else '',ab[side],pt.turn)
            q.respond(net,SimpleNamespace(token_ids=ids,finish_reason=r.finish_reason))
            pending[k]=q
    return complete,detail,pending

def suite(probe,tasks,notes,v,part):
    todo=[t for t in tasks if not dest(part,t).exists()]
    for first in range(0,len(todo),6):
        batch=todo[first:first+6]
        results=[branch(probe,t,notes,v,part) for t in batch]
        live=[q for _,_,p in results for q in p.values()]
        interact(probe.net,live)
        for t,(arms,meta,pending) in zip(batch,results,strict=True):
            arms.update({k:q.dump() for k,q in pending.items()})
            assert set(arms)==set(ARMS)
            save(dest(part,t),dict(meta=meta,arms=arms))
        log('patch-'+part,done=min(first+6,len(todo)),total=len(todo),
            hits=sum(m['hit'] for _,m,_ in results),changed=len(live))

def run(net):
    train=rows('acquisition')
    val=[t for t in train if t.j>=8]
    notes=read(REC/'books.json.gz')
    probe=Probe(net)
    v,detail=fit(probe,train,notes)
    suite(probe,val,notes,v,'val')
    votes=[{k:public(r) for k,r in read(dest('val',t))['arms'].items()} for t in val]
    rule=decide(votes)
    lock=OUT/'locked.json'
    if not lock.exists():
        save(lock,dict(fit=detail,rule=rule,locked=time.time()))
    else:
        chk=read(lock)
        assert chk['rule']==rule and chk['fit']==detail
    log('locked',rule=rule)
    tests=rows('test')
    assert not {t.x['instance_id'] for t in tests}&{t.x['instance_id'] for t in train}
    paired(net,tests,notes,'test')
    suite(probe,tests,notes,v,'test')
    assert all(dest('test',t).exists() for t in tests)
    save(OUT/'done0.json',dict(n=len(tests),meters=net.meters,finished=time.time()))
    log('sealed',n=len(tests))
