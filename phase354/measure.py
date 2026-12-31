"""Recompute the fork statistics, command response and endpoint outcomes. Standard library only."""
import json,math
from pathlib import Path
from statistics import mean
from collections import Counter,defaultdict
from random import Random

ARMS=('Y','G4','C','D','P')

def target(v):
    return 1/(1+math.exp(-math.log(3.)*min(2.,max(-2.,v))))

def gaps(meta,runs,start):
    rows={(x['idx'],x['rep'],x['option']):x for x in runs}
    assert len(rows)==len(runs)==4*len(meta)
    d=[]
    for i,m in enumerate(meta):
        assert i==m['idx'] and m['logged'][0]-m['logged'][1]>=.5
        values=[]
        for r in [start,start+1]:
            a,b=(rows[i,r,j]for j in (0,1))
            assert all(1<=o['steps']<=6 and -4<=o['change']<=4 and (not o['stop']or o['change']<=0)for o in [a,b])
            values.append(a['change']-b['change'])
        d.append(mean(values))
    return d

def choose(meta,rows):
    d=gaps(meta,rows,0)
    use=[i for i,x in enumerate(meta)if x['usable']and d[i]!=0]
    n=len({meta[i]['q']for i in use})
    return dict(differences=d,use=use,parents=n,ready=bool(len(use)>=12 and n>=4))

def schedule(meta,choice):
    assert choice['ready']
    rng=Random(35421);bank=defaultdict(list)
    for j,i in enumerate(choice['use']):bank[meta[i]['q']].append(2*j)
    queue=[];seen=defaultdict(list);plan=[]
    for _ in range(24):
        batch=[]
        for _ in range(4):
            if not queue:queue=sorted(bank);rng.shuffle(queue)
            q=queue.pop()
            if not seen[q]:seen[q]=list(bank[q]);rng.shuffle(seen[q])
            j=seen[q].pop()
            batch.extend([j,j+1])
        plan.append(batch)
    return plan

def probe(calibration,validation):
    meta=calibration['meta'];choice=choose(meta,calibration['runs'])
    assert len(meta)==62 and len({v['q']for v in meta})==8
    d=choice['differences'];u=choice['use'];other=gaps(meta,validation['runs'],2)
    def panel(ids):
        hist=0.;actual=0.;wins=ties=losses=0
        per=Counter();before=Counter()
        for i in ids:
            k=meta[i]['q']
            gain=other[i]*(1 if d[i]>0 else -1)
            hist+=other[i];actual+=gain;per[k]+=gain;before[k]+=other[i]
            wins+=int(gain>0);ties+=int(gain==0);losses+=int(gain<0)
        return dict(n=len(ids),logged=hist,actual=actual,wins=wins,ties=ties,losses=losses,
                 positive=sum(x>0 for x in per.values()),negative=sum(x<0 for x in per.values()),
                 parents=[[k,per[k],before[k]]for k in sorted(per)])
    all_selected=panel(u)
    good=all_selected['actual']>max(0,all_selected['logged'])and all_selected['positive']>=4
    fitset=set(u)
    return dict(choice=choice,check=other,signal=bool(choice['ready'] and good),selected=all_selected,
              reverse=panel([i for i in u if d[i]<0]),agree=panel([i for i in u if d[i]>0]),
              rejected=dict(n=len(meta)-len(u),logged=sum(other[i]for i in range(len(meta))if i not in fitset)),
              all_logged=sum(other),usable=sum(x['usable']for x in meta),
              schedule=schedule(meta,choice)if choice['ready']else [])

def behavior(proof,free,fit):
    answer={}
    choice=proof['choice'];use=choice['use'];gaps=choice['differences']
    for k in ARMS[1:]:
        v=free[k]['data']
        assert len(v)==124 and len(set((x['idx'],x['rep'])for x in v))==124
        assert all(0<=x['idx']<62 and x['rep']in (0,1) and x['pick']in (-2,-1,0,1) for x in v)
        counts=Counter()
        for x in v:
            j=x['idx']
            if j not in use:continue
            c=x['pick']
            counts['invalid' if c==-2 else 'other' if c==-1 else
                   'positive' if c==int(gaps[j]<0)else 'negative']+=1
        assert sum(counts.values())==2*len(use)
        answer[k]={t:counts[t]for t in ('positive','negative','invalid','other')}
        if k=='G4':continue
        f=fit[k];a=f['effects']
        assert [(x['idx'],x['rep'])for x in a]==[(i,j)for i in use for j in range(2)]
        assert f['updates']==len(f['history']) and f['old_kl']<=.02 and all(z['kl']<=.02 for z in f['history'])
        answer[k].update(widen=sum(z['positive']>z['negative']for z in a),
                         increased=sum(z['positive']>0 for z in a),
                         up=mean(z['positive']for z in a),down=mean(z['negative']for z in a))
    return answer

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
    gate=dict(dose=all(fit[k]['updates']==24 for k in ARMS[2:]),signal=signal)
    gate['gain']=all(diff('E','P',k)>=3 for k in ('Y','G4')) and wins('P','G4')>=2
    gate['ablation']=all(diff('E','P',k)>=2 for k in ('C','D'))
    gate['strict']=all(diff('E','P',k,'strict')>=-1 for k in ARMS[:-1])
    gate['retention']=all(macro['P']>=macro[k]-.05-1.e-10 and diff('A','P',k)>=-1 for k in ('Y','G4'))
    gate['advance']=all(gate.values())
    return dict(results=grouped,paired=paired,macro=macro,gate=gate)

def derive(z):
    x=probe(z['calibration'],z['validation'])
    if not x['choice']['ready']:return dict(proof=x,gate=dict(advance=False))
    seen=behavior(x,z['free'],z['fit'])
    return dict(proof=x,observed=seen,**compare(z['records'],z['fit'],x['signal']))

def collect():
    from io328 import read,out,weights
    from chain import row
    from receipt import single
    from trace_old import actions
    z=dict(calibration=read(out('calibration')),validation=read(out('validation')))
    choice=choose(z['calibration']['meta'],z['calibration']['runs'])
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

    z.update(records=records,fit={a:read(Path(weights(a))/'stats.json')for a in ARMS[2:]},
             free={k:read(out('free'+k))for k in ARMS[1:]})
    return dict(**z,**derive(z))

if __name__=='__main__':
    s=json.loads((Path(__file__).resolve().parent/'recorded/summary.json').read_text())
    result=derive(s)
    assert all(v==s[k]for k,v in result.items())
    print(result['gate'])
    print(result['proof']['selected'])
    if 'observed'in result:print(result['observed'])
