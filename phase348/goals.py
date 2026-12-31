"""Counterfactual destinations drawn from observed training goals only."""
from io328 import *
from collections import Counter

ARMS=('n4','I','J','G')
def held(x):
    current=None
    for a in x:
        w=a['act'].split()
        if w[0]=='take':current=w[1:3]
        if w[0] in ('put','move'):current=None
    return current

def example(q,room,goal,prefix):
    w=goal.strip(' .!').split()
    assert w[1]=='two' and prefix and all(x['valid'] for x in prefix)
    word,dst=w[2],w[-1]
    obj=held(prefix)
    assert obj and obj[0]==word and prefix[-1]['after']
    assert sum(x['act'].startswith('take '+word+' ') for x in prefix)==1
    return dict(q=q,room=room,word=word,original=goal,goal=goal,dst=dst,obj=obj,
                prefix=prefix,menu=prefix[-1]['after'])

def create():
    vocab=set()
    for i in range(5):
        root=Path('../trial328' if i<4 else '../trial337')
        rr=read(root/out('x'+str(i)))
        assert len(rr)==(16 if i<4 else 36)
        vocab.update(x['goal'].rstrip(' .!').split()[-1] for x in rr)
    data=[]
    for s in read('cases.json'):
        st=s['prefix']
        if not st or s['side'] or not st[-1]['act'].startswith('take '+s['word']+' '):continue
        if sum(a['act'].startswith('take '+s['word']+' ') for a in st)!=1:continue
        row=example(s['q'],s['room'],s['goal'],st)
        assert s['menu']==row['menu'] and s['dst']==row['dst']
        options=sorted({v.split()[-2] for v in row['menu'] if v.startswith('go to ')
                        and v.split()[-2] in vocab}-{s['dst']})
        for j,place in enumerate([s['dst']]+options):
            txt=s['goal'].rsplit(' ',1)[0]+' '+place+'.'
            assert j>0 or txt==s['goal']
            v=dict(row,dst=place,goal=txt,alt=int(j>0),key=s['idx'],idx=len(data))
            data.append(v)
    assert len(data)==31 and sum(v['alt'] for v in data)==21
    return data

def ordinary():
    """Frozen task prefixes outside the five parents used for teaching."""
    assert Path('sealed').is_file()
    exclude={z['q'] for z in read('cases.json')}
    qs=sorted(set(range(9))-exclude)
    assert len(qs)==4
    traces={q:{} for q in qs}
    rooms=[q.split('/')[0].rsplit('-',1)[-1] for q in read('train.json')]
    for tag in ('n4','I'):
        for ep in read(Path('../trial346')/out('test'+tag)):
            q=ep['q']
            if q not in traces:continue
            word=ep['goal'].split()[2]
            prefix=[]
            for a in ep['steps']:
                if not a['valid']:break
                prefix.append({k:a[k] for k in ('act','obs','menu','after','valid')})
                if a['act'].startswith('take '+word+' '):
                    loc=rooms.index(rooms[q])
                    row=example(q,loc,ep['goal'],prefix)
                    seq=tuple(z['act'] for z in prefix)
                    assert traces[q].setdefault(seq,row)==row
                    break
    panel=[]
    for q in qs:
        opts=traces[q]
        selected=[opts[k]for k in sorted(opts,key=lambda x:(len(x),x))[:2]]
        assert selected
        for j in range(8):
            z=selected[j%len(selected)]
            panel.append(dict(z,idx=len(panel),key=len(panel),alt=0,seed=201000000+q*10000+j*100))
    assert len(panel)==32
    return panel

def matches(rows,notes):
    orig={v['key']:v for v in rows if not v['alt']}
    sizes=Counter()
    params=[]
    for x in rows:
        if not x['alt']:continue
        a,b=orig[x['key']],x
        assert a['prefix']==b['prefix'] and a['menu']==b['menu'] and a['goal']!=b['goal']
        if a['idx'] not in notes or b['idx'] not in notes:
            sizes['no_path']+=1;continue
        pair=[notes[u['idx']] for u in (a,b)]
        if any(not all(r['pool'] for r in seq) for seq in pair):
            sizes['no_text']+=1;continue
        left,right=[seq[0]['y'] for seq in pair]
        joint=next((i for i,(u,v) in enumerate(zip(left,right)) if u!=v),None)
        if joint is None:
            sizes['same_prefix']+=1;continue
        assert left[:joint]==right[:joint] and pair[0][0]['p']!=pair[1][0]['p']
        params.append(dict(q=x['q'],room=x['room'],key=x['key'],a=a['idx'],b=b['idx'],at=joint))
    kinds={rows[v['b']]['dst'] for v in params}
    nr=len({v['room'] for v in params})
    nq=len({v['q'] for v in params})
    info=dict(attempted=len(orig),alternatives=len(rows)-len(orig),matched=len(params),
              discarded=dict(sizes),targets=len(kinds),rooms=nr,questions=nq,
              parents=len({v['key'] for v in params}),
              ready=len(params)>=6 and nq>=3 and nr>=2 and len(kinds)>=2,items=params)
    assert info['matched']+sum(sizes.values())==21
    return params,info
