"""Check the old-goal contrast, release values, training support and paired outcomes."""
import json,math
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean
from credit import audit,choose,schedule,STEPS
ARMS=('G4','U','D','M','T','S','P')

def responses(z,proof):
    cal=z['calibration'];choice=proof['choice']
    keys={(x['idx'],j,r)for x in cal['paths']for j in range(x['length'])for r in (0,1)}
    selected={x['idx']for x in choice['use']}
    answers={}
    for k in ARMS:
        values=z['free'][k]['data']
        assert len(values)==len(keys)
        data={(e['idx'],e['t'],e['rep']):e['pick']for e in values}
        assert set(data)==keys and all(v in (-1,0,1)for v in data.values())
        def count(keep):
            h=Counter()
            for x in cal['paths']:
                i=x['idx'];n=x['length']
                if i not in keep:continue
                for r in range(2):
                    row=[data[i,j,r]for j in range(n)]
                    h.update(dict(n=1,teacher=row.count(1),invalid=row.count(-1),total=n,full=int(min(row)==1),
                         first=int(row[0]==1),take=int(row[1]==1),entry=int(min(row[:2])==1),suffix=int(min(row[2:])==1)))
            return dict(h)
        answers[k]=dict(all=count(range(len(cal['paths']))),chosen=count(selected))
        if k=='G4':continue
        stats=z['fit'][k];batches=schedule(cal,choice,k)
        assert stats['updates']==len(stats['history'])<=STEPS and stats['old_kl']<=.02
        for t,row in enumerate(stats['history']):
            seq=batches[t]
            assert row['step']==t+1 and row['kl']<=.02 and row['tokens']==sum(n for i,v,n in seq)
            assert row['visits']==len(seq)and row['used']==sum(v>0 for i,v,n in seq)
        assert stats['tokens']==sum(x['tokens']for x in stats['history'])
    return answers

def compare(records,fit,signal):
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

    def wins(a,b):
        n=paired['E'][a+'_'+b]['q']
        return n['pos']-n['neg']
    gate=dict(dose=all(fit[k]['updates']==STEPS for k in ARMS[1:]),signal=signal)
    gate['gain']=diff('E','P','G4')>=3 and wins('P','G4')>=2 and diff('outer','P','G4')>=2
    gate['ablation']=all(diff('E','P',k)>=2 for k in ('S','U','D','T','M'))
    gate['strict']=all(diff('E','P',k,'strict')>=-1 for k in ARMS[:-1])
    gate['retention']=macro['P']>=macro['G4']-.05-1.e-10 and diff('A','P','G4')>=-1
    gate['advance']=all(gate.values())
    return dict(results=grouped,paired=paired,macro=macro,gate=gate)

def derive(z):
    proof=audit(z['calibration'],z['validation'])
    if not proof['choice']['ready']:return dict(proof=proof,gate=dict(advance=False))
    return dict(proof=proof,observed=responses(z,proof),**compare(z['records'],z['fit'],proof['signal']))

def collect():
    from io328 import read,out,weights
    from chain import row
    from receipt import single
    from trace_old import actions
    z=dict(calibration=read(out('calibration')),validation=read(out('validation')))
    choice=choose(z['calibration'])
    assert choice==read(out('chosen'))
    if not choice['ready']:
        assert not read('sealed')['models']
        return dict(**z,**derive(z))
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

    z.update(records=records,fit={a:read(Path(weights(a))/'stats.json')for a in ARMS[1:]},
             free={k:read(out('free'+k))for k in ARMS})
    return dict(**z,**derive(z))

if __name__=='__main__':
    s=json.loads((Path(__file__).resolve().parent/'recorded/summary.json').read_text())
    result=derive(s)
    assert all(v==s[k]for k,v in result.items())
    print(result['gate'])
    print(result['proof']['scores'])
    if 'observed'in result:print(result['observed'])
