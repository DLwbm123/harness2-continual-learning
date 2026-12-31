"""Check deferred progress on fresh seeds and full episodes on a separate seed block."""
from pathlib import Path
import json,random
from collections import Counter
from statistics import mean
from records import comparison_summary
ARMS=('n4','Y','R','L','P')

def control(info,cases):
    def cell(i):
        s=cases[i];assert i==s['idx']
        return s['f'],s['stage']
    pool={}
    for i in info['eligible']:pool.setdefault(cell(i),[]).append(i)
    rng=random.Random(35041)
    for k in sorted(pool):rng.shuffle(pool[k])
    return [pool[cell(i)].pop()for i in info['use']]

def verify(rows,info):
    assert len(rows)==160 and len({(x['idx'],x['rep'])for x in rows})==160
    assert all(x['different'] or x['plain']==x['forced']for x in rows)
    check=[v for v in rows if v['rep']>=2]
    out={}
    for group,ids in [('all',info['eligible']),('positive',info['use']),('other',sorted(set(info['eligible'])-set(info['use'])))]:
        traces=[v for v in check if v['idx']in ids]
        out[group]={}
        for label in (-1,0,1,2,3):
            s=[x for x in traces if label==-1 or x['f']==label]
            gain=Counter()
            for x in s:gain[x['f'],x['q']]+=x['forced']-x['plain']
            out[group][str(label)]=dict(n=len(s),start=sum(x['start']for x in s),
                plain=sum(x['plain']for x in s),forced=sum(x['forced']for x in s),
                lost=sum(x['start'] and not x['plain']for x in s),
                regained=sum(x['start'] and not x['plain'] and x['forced']for x in s),
                pos=sum(v>0 for v in gain.values()),neg=sum(v<0 for v in gain.values()))
    return out

def compare(records,proof):
    grouped={};paired={}
    ref={(f,q,r)for f in range(5)for q in range(9 if f==4 else 4)for r in range(8 if f in (0,4)else 4)}
    assert set(records)==set(ARMS)
    for v in records.values():
        assert len(v)==152 and {(x['f'],x['q'],x['r'])for x in v}==ref
    for k in ('A','B','C','D','E','old','outer'):
        def select(x):
            if k=='old':return x['f']<4
            if k=='outer':return x['f']==4 and not x['demo']
            return x['f']=='ABCDE'.index(k)
        data={a:sorted([x for x in rr if select(x)],key=lambda u:(u['f'],u['q'],u['r']))for a,rr in records.items()}
        grouped[k]={a:dict(n=len(rr),**{col:sum(x[col]for x in rr)
                  for col in ('full','clean','wrong','strict','placed','bad','tokens','actions','premature')})for a,rr in data.items()}
        def stats(left,right):
            net=[];rooms=Counter();parents=Counter()
            for x,y in zip(left,right,strict=True):
                assert all(x[t]==y[t]for t in ('f','q','r','layout','demo'))
                d=x['clean']-y['clean']
                net.append(d);rooms[x['layout']]+=d;parents[x['f'],x['q']]+=d
            def count(v):
                return dict(net=[v[q] for q in sorted(v)],pos=sum(y>0 for y in v.values()),
                            neg=sum(y<0 for y in v.values()),tie=sum(y==0 for y in v.values()))
            return dict(delta=sum(net),wins=net.count(1),losses=net.count(-1),ties=net.count(0),
                        held=sum(v['clean']for v in right)-net.count(-1),q=count(parents),layouts=count(rooms))
        paired[k]={a+'_'+b:stats(data[a],data[b])for a in ARMS for b in ARMS if a!=b}
    def diff(k,a,b,m='clean'):return grouped[k][a][m]-grouped[k][b][m]
    def keep(k,a):return paired[k][a+'_n4']['held']
    def check(a):
        v=paired['E'][a+'_n4']
        primary=v['delta']>=3 and v['q']['pos']-v['q']['neg']>=2 and diff('E',a,'n4','strict')>=0
        stable=min(diff('E',a,'Y',m)for m in ('strict','clean'))>=-2 and diff('outer',a,'Y','wrong')<=2
        previous=all(diff('A',a,t)>=-1 and diff('old',a,t)>=-2 for t in ('n4','Y'))
        gain=diff('old',a,'Y')>=3 and keep('old',a)>=keep('old','Y')+2
        retains=diff('C',a,'Y')>=2 and keep('C',a)>=keep('C','Y')+1 and diff('old',a,'Y')>=0 and keep('old',a)>keep('old','Y')
        return dict(acquired=primary,stable=stable,old=previous,gain=gain,heat=retains,
                    advance=primary and stable and previous and (gain or retains))
    gate={a:check(a) for a in ('R','L','P')}
    x=proof['positive']['-1'];y=proof['other']['-1']
    gate['signal']=bool(x['n'] and y['n'] and x['forced']-x['plain']>=2 and x['pos']>x['neg']
                   and (x['forced']-x['plain'])*y['n']>(y['forced']-y['plain'])*x['n'])
    gate['value']=gate['signal'] and diff('old','P','R')>=2 and keep('old','P')>keep('old','R') and diff('E','P','R')>=-2
    gate['direction']=diff('E','P','L')>=2 and diff('old','P','L')>=0 and keep('old','P')>=keep('old','L')
    passing=[a for a in ('R','L','P')if gate[a]['advance']]
    gate['chosen']=max(passing,key=lambda tag:(keep('old',tag),grouped['E'][tag]['clean'],
                    grouped['old'][tag]['clean'],{'R':1,'L':2,'P':0}[tag]))if passing else None
    return dict(results=grouped,paired=paired,gate=gate)

def common():
    from io328 import read,out
    info=read(out('chosen'))
    a=read(out('comparisons'))
    assert a['summary']==comparison_summary(a['rows'],info)
    proof=verify(a['rows'],info)
    return dict(selection=info,comparisons=a,proof=proof)

def collect():
    from io328 import read,out,weights
    from chain import row
    from receipt import single
    from trace_old import actions
    header=common()
    assert read('sealed')['models']==list(ARMS)
    ids=read('cohort.json')
    rooms=[k.split('/')[0].rsplit('-',1)[-1]for group in ids for k in group]
    demo={x['q']for x in read('cases.json')}
    records={}
    for tag in ARMS:
        runs=[]
        for v in read(out('new'+tag))+read(out('old'+tag)):
            f,q,r=v['f'],v['q'],v['rep']
            loc=ids[f][q].split('/')[0].rsplit('-',1)[-1]
            assert v['fallback']==sum(not a['valid'] for a in v['steps'])
            strict=full=int(v['reward']==1)
            placed=wrong=early=0
            if f==4:
                x=row(v);first=single(v)
                strict=x['strict'];placed=x['first_place'];wrong=int(first['placed']==0)
            else:early=actions(v)['premature']
            runs.append(dict(f=f,q=q,r=r,layout=rooms.index(loc),demo=int(f==4 and q in demo),
                actions=v['n'],tokens=v['tokens'],bad=v['fallback'],premature=early,full=full,
                strict=strict,placed=placed,wrong=wrong,clean=int(strict and not v['fallback'])))
        records[tag]=runs
    fit={tag:read(Path(weights(tag))/'stats.json')for tag in ('R','L','P')}
    return dict(stage='completed',**header,records=records,fit=fit,shuffle=read(out('shuffle')),**compare(records,header['proof']))

if __name__=='__main__':
    z=json.loads((Path(__file__).resolve().parent/'recorded/summary.json').read_text())
    assert verify(z['comparisons']['rows'],z['selection'])==z['proof']
    assert z['comparisons']['summary']==comparison_summary(z['comparisons']['rows'],z['selection'])
    print(z['proof']['positive']['-1'])
    if z['stage']=='completed':
        v=compare(z['records'],z['proof'])
        assert all(v[k]==z[k]for k in v)
        print(v['gate'])
