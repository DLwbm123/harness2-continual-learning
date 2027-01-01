"""Audit real starts, no-gradient teacher prefixes, grouped updates and unassisted endpoints."""
from pathlib import Path
import json
from collections import Counter
from schedule import PLAN,TRAIN,ROUNDS,N,label,path,select,assignment,shuffle,grouped,arms

OUTER=(1,2,4,6)
def eligible(guide):
    chosen=guide['P']['choice']
    held=[x['q']for x in chosen if x['cuts'][2]>0]
    return len(held)>=6 and len(set(held).intersection(OUTER))>=2

def support(z):
    guide=z['teachers']
    assert guide['allowed']==eligible(guide)
    for k in ('P','B'):
        assert guide[k]['choice']==select(guide[k]['data'])
        for x in guide[k]['data']:
            valid=[v for v in x['cuts']if v]
            assert valid==sorted(set(valid))and all(1<=v<=x['steps']for v in valid)
    if not guide['allowed']:return {}
    st=z['groups'];table={}
    for k in TRAIN:
        by=st[k];updates=z['stats'][k]
        teacher='B'if k=='B'else 'P'
        assert len(by)==len(updates)==ROUNDS
        for n,(b,u)in enumerate(zip(by,updates,strict=True),1):
            expected=assignment(k,n,guide[teacher]['choice'],st[teacher][:n-1])
            assert len(b)==9 and all(0<=r['t']<=8 for r in expected)
            assert u['questions']==len(b)and u['tokens']==sum(g['targets']for g in b)
            assert 0<=u['mean_kl']<=.02000001 and not u['teaching']['count'] and not u['teaching']['norm']
            assert u['mode']=='plain' and not u['gates']
            assert u['active']<=sum(len(set(g['scores']))>1 for g in b)
            for q,(got,want)in enumerate(zip(b,expected,strict=True)):
                assert all(got[j]==want[j]for j in ('q','stage','t','rep'))
                perm=shuffle(q,n)if k=='S'else list(range(N))
                assert got['assigned']==[got['scores'][i]for i in perm]
                assert len(got['scores'])==N and all(0<=x<=1 for x in got['scores'])
                assert got['pre']==max(0,got['stage']-1)and 0<got['actions']<=N*(16-got['t'])
                assert got['success']<=got['strict']==got['progress'].count(4)
                assert got['strict']-got['success']<=got['bad']
        flat=[v for rr in by for v in rr]
        assert len(flat)==9*ROUNDS
        sel=lambda subset:grouped([v for v in flat if subset(v)])
        table[k]=dict(all=grouped(flat),outer=sel(lambda v:v['q']in OUTER),
            arms=[sel(lambda v:v['stage']==j)for j in range(4)],
            outer_arms=[sel(lambda v:v['q']in OUTER and v['stage']==j)for j in range(4)],
            rounds=[grouped(r)for r in by],updates=sum(x['update']for x in updates),
            active=sum(x['active']for x in updates),peak=max(x['mean_kl']for x in updates))
    assert table['R']['all']['released']==0
    assert all(table[k]['arms'][0]['groups']>=3*ROUNDS for k in TRAIN)
    for n in range(ROUNDS):
        assert [(x['stage'],x['t'])for x in st['S'][n]]==[(x['stage'],x['t'])for x in st['P'][n]]
    for x in ('scores','progress','success','strict','bad','tokens'):
        assert all([g[x]for g in st[k][0]]==[g[x]for g in st['R'][0]] for k in TRAIN)
    return table

def compare(records,fit):
    ARMS=arms()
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
                  for col in ('full','clean','wrong','strict','placed','bad','tokens','actions','premature','first_ok','picked')})for a,rr in data.items()}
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
    def score(a):
        return sum(grouped[f][a]['clean']/grouped[f][a]['n']for f in 'ABCD')/4.
    macro={a:score(a)for a in ARMS}


    h=paired['E']['P_R']['q']
    gate=dict(dose=all(fit[k]['updates']==ROUNDS for k in TRAIN),
              coverage=diff('outer','P','R')>=2,
              opening=diff('E','P','R')>=4 and diff('E','P','G4')>=4 and h['pos']-h['neg']>=2,
              feedback=diff('E','P','S')>=3,
              strict=all(diff('E','P',k,'strict')>=-1 for k in ('R','G4','S')),
              retention=macro['P']>=macro['G4']-.05-1.e-10 and diff('A','P','G4')>=-1)
    gate['advance']=all(gate.values())
    model=diff('E','P','B')>=3
    return dict(results=grouped,paired=paired,macro=macro,gate=gate,teacher_gap=model)

def derive(z):
    evidence=support(z)
    if not evidence:return dict(training={},gate=dict(advance=False))
    return dict(training=evidence,**compare(z['records'],evidence))

def collect():
    from io328 import read,out,weights
    from chain import row
    from receipt import single
    from trace_old import actions
    z=dict(teachers=read(out('teachers')))
    if not z['teachers']['allowed']:
        assert not read('sealed')['models']
        return dict(**z,**derive(z))
    ARMS=arms()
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
            placed=wrong=early=picked=first_ok=0
            if f==4:
                x=row(v);first=single(v)
                strict=x['strict'];placed=x['first_place'];wrong=int(first['placed']==0)
                picked=first['picked'];first_ok=int(first['placed']==1)
            else:early=actions(v)['premature']
            runs.append(dict(f=f,q=q,r=r,layout=rooms.index(loc),demo=int(f==4 and q in demo),
                picked=picked,first_ok=first_ok,actions=v['n'],tokens=v['tokens'],bad=v['fallback'],premature=early,full=full,
                strict=strict,placed=placed,wrong=wrong,clean=int(strict and not v['fallback'])))
        records[tag]=runs

    assert set(range(9))-demo==set(OUTER)
    z.update(records=records,
             groups={k:[read(out('stats'+k+str(n)))for n in range(1,ROUNDS+1)]for k in TRAIN},
             stats={k:[read(Path(weights(label(k,n)))/'stats.json')for n in range(1,ROUNDS+1)]for k in TRAIN})
    return dict(**z,**derive(z))

if __name__=='__main__':
    s=json.loads((Path(__file__).resolve().parent/'recorded/summary.json').read_text())
    result=derive(s)
    assert all(v==s[k]for k,v in result.items())
    print(result['gate'])
    for k,x in result['training'].items():print(k,x['all'])
