"""Discover changes in feasibility using only observed training events."""
import re
from collections import Counter

ARMS=('n4','I','X')

def extract(paths,cases):
    from ledger import progress
    index={(v['q'],tuple(x['act'] for x in v['prefix'])):v for v in cases}
    assert len(index)==len(cases)==111
    pairs={}
    for seq in paths:
        if 'M' not in seq['members']:continue
        q=seq['q']
        path=seq['path']
        before=[]
        for i,st in enumerate(path):
            x=index[q,tuple(before)]
            b=st['act']
            assert st['valid'] and b in x['accepted'] and x['prefix']==path[:i]
            f=lambda j:progress(path[:j],x['word'],x['dst'])['value']
            if i and f(i+1)>f(i) and b not in path[i-1]['menu']:
                y=index[q,tuple(before[:-1])]
                a=before[-1]
                assert a in y['menu'] and b in x['menu'] and a!=b
                key=y['idx'],x['idx'],a,b
                pairs[key]=dict(q=q,room=x['room'],side=x['side'],left=y['idx'],right=x['idx'],
                                 a=a,b=b,kind=b.split()[0])
            before.append(b)
        assert progress(path,x['word'],x['dst'])['strict']
    rows=[pairs[key] for key in sorted(pairs)]
    assert len(rows)==43 and len({v[k] for v in rows for k in ('left','right')})==86
    return rows

def status(x):
    active=None
    for s in x['prefix']:
        w=s['act'].split()
        if w[0]=='take':active=tuple(w[1:3])
        if w[0] in ('put','move'):active=None
    if not active or active[0]!=x['word']:return 'free',None
    ready=any(w[0] in ('move','put') and tuple(w[1:3])==active and w[-2]==x['dst']
              for w in (a.split() for a in x['menu']))
    return ('second' if x['side'] else 'first')+('_yes' if ready else '_no'),active

def parse_error(text,x):
    if 'Action:' not in text:return 'marker'
    body=text.rsplit('Action:',1)[1].strip()
    if not body:return 'empty'
    cmd=re.findall('[a-z0-9]+',body.splitlines()[0].lower())
    if not cmd:return 'empty'
    key,held=status(x)
    if cmd[0] in ('move','put'):
        if (held and key.endswith('_no') and tuple(cmd[1:3])==held and x['dst'] in cmd[3:]):
            return 'premature'
        return 'place'
    if cmd[0]=='go':return 'navigate'
    return 'other'

def behavior(cases,edges,choices,reference=None):
    used={v[k] for v in edges for k in ('left','right')}
    assert len(choices)==len(cases) and all(len(r)==4 for r in choices)
    states=[]
    for i,x in enumerate(cases):
        assert x['idx']==i
        hits=choices[i]
        cond,held=status(x)
        def ok(v):
            if not v['a'] or not held:return False
            text=v['a'].split()
            opts=('put','move') if cond.endswith('_yes') else ('go',)
            return text[0] in opts and text[-2]==x['dst']
        states.append(dict(idx=i,q=x['q'],used=i in used,role=cond,attempts=len(hits),
                    on_path=sum(h['a'] in x['accepted'] for h in hits),toward=sum(ok(v) for v in hits),
                    errors=sum(not v['a'] for v in hits),initial=sum(bool(v['first']) for v in hits),
                    premature=sum(v['first']=='premature' for v in hits),
                    twice=sum(v['first']=='premature' and v['second']=='premature' for v in hits),
                    bad_first=sum(v['first']=='premature' and not v['a'] for v in hits),
                    same=sum(v['a']==r for v,r in zip(hits,reference[i],strict=True)) if reference else None))
    results=[]
    for j,z in enumerate(edges):
        a=choices[z['left']];b=choices[z['right']]
        pred=[int(t['a']==z['a']) for t in a]
        succ=[int(t['a']==z['b']) for t in b]
        results.append(dict(idx=j,q=z['q'],room=z['room'],side=z['side'],kind=z['kind'],a=pred,b=succ,
                            both=[p*q for p,q in zip(pred,succ,strict=True)]))
    return dict(states=states,edges=results)

def groups(rows):
    sel=lambda group:{k:sum(v[k] for v in group) for k in
        ('attempts','on_path','toward','errors','initial','premature','twice','bad_first')}
    out={name:sel([x for x in rows if x['role']==name]) for name in sorted({x['role'] for x in rows})}
    out['other']=sel([x for x in rows if not x['used']])
    out['trained']=sel([x for x in rows if x['used']])
    out['all']=sel(rows)
    return out

def edge_scores(rows):
    agg={}
    for role in sorted({str(x['side'])+'_'+x['kind'] for x in rows}|{'all'}):
        block=[x for x in rows if role=='all' or str(x['side'])+'_'+x['kind']==role]
        agg[role]=dict(n=len(block)*4,**{k:sum(sum(v[k]) for v in block) for k in ('a','b','both')})
    return agg
