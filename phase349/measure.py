"""Outcomes from logged actions only, with old and new panels kept separate."""
from pathlib import Path
import json
from collections import Counter
from statistics import mean
ARMS=('n4','Y','U','B')

def analysis(records):
    all_out={};pairs={};level={};roll={}
    expected={(f,q,r) for f in range(5) for q in range(9 if f==4 else 4)for r in range(8 if f in (0,4) else 4)}
    assert set(records)==set(ARMS) and len(expected)==152
    for tag,rows in records.items():
        keys={(u['f'],u['q'],u['r']) for u in rows}
        assert keys==expected and len(rows)==152
        roll[tag]=sorted(rows,key=lambda x:(x['f'],x['q'],x['r']))
    def pack(rows):
        return dict(n=len(rows),v=mean(u['v']for u in rows),
              **{k:sum(x[k] for x in rows)for k in ('actions','tries','tokens','bad','full','clean','strict','placed','wrong')})
    def compare(xs,ys):
        net=[];by={};rooms=Counter();seeds=Counter()
        for x,y in zip(xs,ys,strict=True):
            assert all(x[k]==y[k] for k in ('f','q','r','layout','demo'))
            d=x['clean']-y['clean']
            net.append(d)
            q=x['f'],x['q']
            by[q]=by.get(q,0)+d
            rooms[x['layout']]+=d;seeds[x['r']]+=d
        def report(v):
            return dict(vals=[v[k]for k in sorted(v)],positive=sum(x>0 for x in v.values()),
                 negative=sum(x<0 for x in v.values()),tie=sum(x==0 for x in v.values()))
        return dict(delta=sum(net),wins=net.count(1),losses=net.count(-1),tie=net.count(0),
              held=sum(y['clean'] for y in ys)-net.count(-1),q=report(by),layout=report(rooms),seed=report(seeds),
              **{k:sum(x[k] for x in xs)-sum(y[k] for y in ys) for k in ('strict','placed','wrong')})
    for key in ('A','B','C','D','old','E','outside','seen'):
        def select(x):
            if key=='old':return x['f']<4
            if key in ('outside','seen'):return x['f']==4 and x['demo']==int(key=='seen')
            return x['f']=='ABCDE'.index(key)
        filt={tag:[v for v in r if select(v)]for tag,r in roll.items()}
        all_out[key]={tag:pack(v)for tag,v in filt.items()}
        pairs[key]={a+'_'+b:compare(x,y)for a,x in filt.items()for b,y in filt.items()if a!=b}
    def boost(t):return t['delta']>=3 and t['q']['positive']-t['q']['negative']>=2
    def retained(tag,key):return pairs[key][tag+'_n4']['held']
    def qualify(tag):
        e=pairs['E'];a=pairs['A'];old=pairs['old']
        sn=tag+'_n4';sy=tag+'_Y'
        acquired=boost(e[sn]) and e[sn]['placed']>=0 and e[sn]['strict']>=0
        preserved=e[sy]['delta']>=-2 and e[sy]['strict']>=-2
        stable=all(a[k]['delta']>=-1 and old[k]['delta']>=-2 for k in (sn,sy))
        stable=stable and pairs['outside'][sy]['wrong']<=2
        gain_a=a[sy]['delta']>=2 and retained(tag,'A')>retained('Y','A')
        gain_old=old[sy]['delta']>=3 and retained(tag,'old')>retained('Y','old') and a[sy]['delta']>=0
        gain_e=boost(e[sy]) and a[sy]['delta']>=0 and old[sy]['delta']>=0
        return dict(acquired=acquired,preserved=preserved,stable=stable,
               gain_a=gain_a,gain_old=gain_old,gain_e=gain_e,
               advance=acquired and preserved and stable and (gain_a or gain_old or gain_e))
    gate={tag:qualify(tag)for tag in ('U','B')}
    passing=[k for k in ('U','B')if gate[k]['advance']]
    def score(tag):return (retained(tag,'old'),all_out['E'][tag]['clean'],all_out['A'][tag]['clean'],tag=='U')
    gate['chosen']=max(passing,key=score) if passing else None
    gate['pair']=retained('B','old')>retained('U','old') and pairs['E']['B_U']['delta']>=0
    gate['loss_a']=pairs['A']['Y_n4']['delta']<0
    gate['loss_old']=pairs['old']['Y_n4']['delta']<0
    return dict(results=all_out,paired=pairs,gate=gate)

def collect():
    from io328 import read,out,weights
    from chain import row
    from receipt import single
    assert read('sealed')['models']==list(ARMS)
    ids=read('cohort.json')
    rooms=[k.split('/')[0].rsplit('-',1)[-1]for group in ids for k in group]
    demo={x['q']for x in read('cases.json')}
    assert len(demo)==5
    states={};fit={}
    for tag in ARMS:
        states[tag]=[]
        if tag!='n4':fit[tag]=read(Path(weights(tag))/'stats.json')
        for v in read(out('new'+tag))+read(out('old'+tag)):
            f,q,r=v['f'],v['q'],v['rep']
            loc=ids[f][q].split('/')[0].rsplit('-',1)[-1]
            assert v['fallback']==sum(not a['valid'] for a in v['steps'])
            strict=full=int(v['reward']==1)
            placed=wrong=0
            if f==4:
                x=row(v);first=single(v)
                strict=x['strict'];placed=x['first_place'];wrong=int(first['placed']==0)
            states[tag].append(dict(f=f,q=q,r=r,layout=rooms.index(loc),demo=int(f==4 and q in demo),
                actions=v['n'],tries=v['tries'],tokens=v['tokens'],bad=v['fallback'],v=v['reward'],
                full=full,strict=strict,placed=placed,wrong=wrong,clean=int(strict and not v['fallback'])))
    return dict(stage='completed',source=read('source.json'),coverage=read(out('coverage')),fit=fit,
                drift=read(out('drift')),records=states,**analysis(states))

if __name__=='__main__':
    z=json.loads((Path(__file__).resolve().parent/'recorded/summary.json').read_text())
    x=analysis(z['records']);assert all(v==z[k] for k,v in x.items())
    print('checks',x['gate'])
    for key in ('A','B','C','D','old','E'):
        print(key,{a:v['clean'] for a,v in x['results'][key].items()})
