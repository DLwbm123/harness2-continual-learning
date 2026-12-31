"""Assessment on a fresh seed block on the same training questions."""
import json
from pathlib import Path
from statistics import mean
from collections import Counter
TRAIN={'G':'plain','S':'permute','H':'noF','L':'live'}
ARMS=('n4','Y','G4','S4','H4','L4')
def training_data(branch,step):
    return Path('output')/('group'+('G'if step==1 else branch)+str(step)+'.json')

def batches():
    from io328 import read,weights
    result={}
    for k,variant in TRAIN.items():
        result[k]=[]
        for j in range(1,5):
            items=read(training_data(k,j))
            check=read(Path(weights(k+str(j)))/'stats.json')
            assert len(items)==36 and {(x['q'],x['rep'])for x in items}=={(q,r)for q in range(9)for r in range(4)}
            assert check['mode']==variant and check['questions']==9
            assert sum(len(r['y'])for z in items for r in z['rows'])==check['tokens']
            progress=[[x['reward']for x in items if x['q']==q]for q in range(9)]
            assert sum(len(set(v))>1 for v in progress)==check['active']
            result[k].append(dict(step=j,stats=check,progress=progress,rate=mean(x['reward']for x in items),
                      tokens=sum(v['tokens']for v in items),actions=sum(v['n']for v in items),
                      bad=sum(v['fallback']for v in items),success=sum(v['reward']==1 for v in items)))
    assert all(result[k][0]['progress']==result['G'][0]['progress']for k in TRAIN)
    return result

def compare(records,training):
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
    steps={a+'4':sum(v['stats']['update']for v in vs)for a,vs in training.items()}
    assert set(steps)==set(ARMS[2:]) and all(len(training[k])==4 for k in TRAIN)
    gate={}
    rows=[]
    for other in ('S4','G4','Y'):
        delta=paired['E']['L4_'+other]
        q=delta['q'];qn=q['pos']-q['neg']
        rows.append(dict(ref=other,delta=delta['delta'],parents=qn,strict=diff('E','L4',other,'strict')))
    gate['clean']=min(y['delta']for y in rows)>=3 and diff('E','L4','n4')>0
    gate['parents']=min(y['parents']for y in rows if y['ref']!='Y')>=2
    gate['strict']=min(y['strict']for y in rows)>=-1
    against=('n4','Y','G4')
    gate['single']=min(diff('A','L4',a)for a in against)>=-1
    gate['old']=all(macro['L4']-macro[a]>=-.05-1.e-10 for a in against)
    gate['updates']=all(steps[k]==4 for k in ('L4','G4','S4'))
    gate['advance']=all(gate.values())
    gate['isolate']=bool(gate['advance']and diff('E','L4','H4')>=2 and steps['H4']==4)
    return dict(results=grouped,paired=paired,gate=gate,macro=macro,steps=steps)

def collect():
    from io328 import read,out,weights
    from chain import row
    from receipt import single
    from trace_old import actions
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
    training=batches()
    return dict(training=training,records=records,**compare(records,training))

if __name__=='__main__':
    z=json.loads((Path(__file__).resolve().parent/'recorded/summary.json').read_text())
    a=compare(z['records'],z['training'])
    assert all(v==z[k]for k,v in a.items())
    print('gate',a['gate'])
    print('clean',[(k,a['results']['E'][k]['clean'])for k in ARMS])

