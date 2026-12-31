"""Recompute the intervention, projection and unassisted endpoints using the anonymous record."""
import json,math
from pathlib import Path
from statistics import mean
from collections import Counter,defaultdict
from random import Random
from target import project

ARMS=('G4','A','F','H','U','P')

def gaps(meta,runs,start):
    rows={(x['idx'],x['rep'],x['option']):x for x in runs}
    assert len(rows)==len(runs)==4*len(meta)
    pairs=[]
    for i,m in enumerate(meta):
        assert i==m['idx'] and m['stage'] in (1,2,3) and 0<=m['q']<9 and m['visits']
        values=[]
        for r in (start,start+1):
            a,b=(rows[i,r,j]for j in (0,1))
            assert all(1<=o['steps']<=6 and -4<=o['change']<=4 and (not o['stop']or o['change']<=0)for o in (a,b))
            values.append(a['change']-b['change'])
        pairs.append(values)
    return pairs

def choose(meta,rows):
    dd=gaps(meta,rows,0)
    d=[mean(v)for v in dd]
    use=[i for i,g in enumerate(dd)if min(g)>=0 and max(g)>0]
    n=len({meta[i]['q']for i in use})
    visits=[j for i in use for j in meta[i]['visits']]
    return dict(differences=d,use=use,visits=visits,parents=n,ready=bool(len(use)>=8 and n>=3))

def schedule(indices):
    rng=Random(35521);pool=[];plan=[]
    assert indices and len(set(indices))==len(indices)
    for _ in range(24):
        batch=[]
        for _ in range(8):
            if not pool:
                pool=list(indices);rng.shuffle(pool)
            batch.append(pool.pop())
        plan.append(batch)
    return plan

def probe(calibration,validation):
    meta=calibration['meta'];choice=choose(meta,calibration['runs'])
    ix=[i for i,m in enumerate(meta)for _ in m['visits']]
    assert len(meta)<=80 and len(ix)==calibration['training']['selected_visits']
    assert [j for m in meta for j in m['visits']]==list(range(len(ix)))
    d=choice['differences'];u=choice['use'];hold=gaps(meta,validation['runs'],2)
    check=[mean(t)for t in hold]
    def panel(ids):
        per=Counter();nums=Counter();sums=Counter()
        for i in ids:
            k=meta[i]['q']
            per[k]+=check[i];sums[k]+=d[i];nums[k]+=1
        total=sum(check[i]for i in ids)
        visits=sum(len(meta[i]['visits'])for i in ids)
        return dict(n=len(ids),visits=visits,total=total,initial=sum(d[i]for i in ids),
                avg=total/len(ids)if ids else None,
                weighted=sum(check[i]*len(meta[i]['visits'])for i in ids)/visits if visits else None,
                wins=sum(check[i]>0 for i in ids),losses=sum(check[i]<0 for i in ids),
                ties=sum(check[i]==0 for i in ids),confirmed=sum(min(hold[i])>=0 and max(hold[i])>0 for i in ids),
                proposals=sum(meta[i]['proposal_walk']for i in ids),actual=sum(meta[i]['actual_walk']for i in ids),
                positive=sum(x>0 for x in per.values()),negative=sum(x<0 for x in per.values()),
                parents=[[k,nums[k],sums[k],per[k]]for k in sorted(per)])
    selected=panel(u);rejected=panel([i for i in range(len(meta))if i not in u])
    good=(choice['ready']and rejected['n']>0 and selected['avg']>max(0,rejected['avg'])and selected['positive']>=3)
    return dict(choice=choice,check=check,source=ix,signal=bool(good),selected=selected,rejected=rejected,
                stages=[panel([i for i in u if meta[i]['stage']==z])for z in (1,2,3)])

def projected(proof,projection):
    choice=proof['choice'];keep=choice['visits'];idx=proof['source']
    initial=projection['initial'];d=choice['differences']
    assert len(initial)==len(idx)==len(projection['branches'])==len(projection['lengths'])
    assert all(0<j<=n+1 for n,j in zip(projection['lengths'],projection['branches'],strict=True))
    for k in ('P','U'):
        z=project([initial[j]for j in keep],[d[idx[j]]for j in keep],k=='P')
        got=projection['solutions'][k]
        for a in ('dual','expected','possible'):
            assert math.isclose(z[a],got[a],rel_tol=1.e-8,abs_tol=1.e-10)
        assert all(abs(x-y)<1.e-8 for x,y in zip(got['weights'],z['weights'],strict=True))
    u,p=(projection['solutions'][a]['weights']for a in ('U','P'))
    return max(abs((a-b)*(-math.expm1(initial[j])))for a,b,j in zip(u,p,keep,strict=True))>1.e-6

def behavior(proof,free,fit,projection):
    choice=proof['choice'];keep=choice['visits'];use=choice['use'];idx=proof['source']
    base=projection['initial'];d=choice['differences'];check=proof['check'];n=len(check)
    answer={}
    for k in ARMS:
        v=free[k]['data']
        assert len(v)==2*n and {(x['idx'],x['rep'])for x in v}=={(i,t)for i in range(n)for t in (0,1)}
        assert all(x['pick']in(-2,-1,0,1)for x in v)
        def count(ids):
            c=Counter(x['pick']for x in v if x['idx']in ids)
            return dict(proposal=c[0],original=c[1],other=c[-1],invalid=c[-2])
        after=base
        if k!='G4':
            f=fit[k];after=f['after']
            assert f['updates']==len(f['history'])<=24 and f['old_kl']<=.02 and all(h['kl']<=.02 for h in f['history'])
            batches=schedule(range(len(idx))if k=='A'else keep)
            length=projection['lengths' if k in ('A','F')else 'branches']
            for t,row in enumerate(f['history']):
                assert row['step']==t+1 and row['tokens']==sum(length[j]for j in batches[t])
        assert len(after)==len(base) and all(math.isfinite(a)and a<=1.e-10 for a in after)
        delta={j:math.exp(after[j])-math.exp(base[j])for j in keep}
        answer[k]=dict(selected=count(use),all=count(range(n)),increase=sum(x>0 for x in delta.values()),
                 probability=round(mean(math.exp(after[j])for j in keep),10),
                 realized=round(sum(d[idx[j]]*x for j,x in delta.items()),10),
                 audit=round(sum(check[idx[j]]*x for j,x in delta.items()),10))
    return answer

def compare(records,fit,signal,different):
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
    gate=dict(dose=all(fit[k]['updates']==24 for k in ARMS[1:]),signal=signal,different=different)
    gate['gain']=diff('E','P','G4')>=3 and wins('P','G4')>=2 and diff('outer','P','G4')>=2
    gate['ablation']=all(diff('E','P',k)>=2 for k in ('A','F','H','U'))
    gate['strict']=all(diff('E','P',k,'strict')>=-1 for k in ARMS[:-1])
    gate['retention']=macro['P']>=macro['G4']-.05-1.e-10 and diff('A','P','G4')>=-1
    gate['advance']=all(gate.values())
    return dict(results=grouped,paired=paired,macro=macro,gate=gate)

def derive(z):
    x=probe(z['calibration'],z['validation'])
    if not x['choice']['ready']:return dict(proof=x,gate=dict(advance=False))
    different=projected(x,z['projection'])
    seen=behavior(x,z['free'],z['fit'],z['projection'])
    return dict(proof=x,observed=seen,**compare(z['records'],z['fit'],x['signal'],different))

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

    z.update(records=records,projection=read(out('projection')),fit={a:read(Path(weights(a))/'stats.json')for a in ARMS[1:]},
             free={k:read(out('free'+k))for k in ARMS})
    return dict(**z,**derive(z))

if __name__=='__main__':
    s=json.loads((Path(__file__).resolve().parent/'recorded/summary.json').read_text())
    result=derive(s)
    assert all(v==s[k]for k,v in result.items())
    print(result['gate'])
    print(result['proof']['selected'])
    if 'observed'in result:print(result['observed'])
