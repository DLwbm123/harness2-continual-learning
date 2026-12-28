"""Finite-population matched switching contrasts. All values are increments over U."""
import json,math
from pathlib import Path
from statistics import mean

def detail(total,cells,clean=False):
    P=sum(x['p'] for x in cells)
    n=sum(x['p']+x['c'] for x in cells)
    assert P<=n<=total and len(set(x['g'] for x in cells))==len(cells)
    result=dict(N=total,n=n,p=P,m=sum(x['m'] for x in cells),disc=0.,D=0.,A=0.,H=0.,var_A=0.,var_H=0.,
                plus=0,minus=0,cut=0,ctrl_cut=0,census=0,without_comparator=0)
    for x in cells:
        p,c,m=x['p'],x['c'],x['m']
        assert m==(min(c,max(2,p)) if P else 0)
        pos,rest=x['selected'],x['control']
        assert pos['n']==p and rest['n']==m and c+p>0
        key='uncut_sum' if clean else 'sum'
        observed=pos[key]
        non=rest[key]*c/m if m else 0.
        z=observed+non
        result['disc']+=pos['first']/total
        result['D']+=observed/total
        result['plus']+=pos['improve_uncut' if clean else 'plus']
        result['minus']+=pos['decline_uncut' if clean else 'minus']
        result['cut']+=pos['cut']
        result['ctrl_cut']+=rest['cut']
        result['census']+=int(c==m)
        result['without_comparator']+=int(c==0 and p>0)
        for a,frac in [('A',P/n),('H',p/(p+c))]:
            result[a]+=frac*z/total
            if not clean and m<c and frac:
                assert m>=2
                sample_var=max(0.,(rest['squares']-rest['sum']**2/m)/(m-1))
                result['var_'+a]+=(frac*c/total)**2*(1-m/c)*sample_var/m
    if clean:
        for k in ('var_A','var_H'):del result[k]
    return result

def aggregate(data,clean=False):
    sizes=data['sizes']
    assert len(sizes)==8 and sum(sizes)==229
    sc=[detail(N,[x for x in data['strata'] if x['scene']==4+i],clean) for i,N in enumerate(sizes)]
    total={k:sum(x[k] for x in sc) for k in ('N','n','p','m','plus','minus','cut','ctrl_cut','census','without_comparator')}
    total['tie']=total['p']-total['plus']-total['minus']
    total['strata']=len(data['strata'])
    rates={k:mean(x[k] for x in sc) for k in ('disc','D','A','H')}
    effects={}
    for b in ('U','A','H'):
        gaps=[x['D']-x.get(b,0.) for x in sc]
        omitted=[mean(gaps[:i]+gaps[i+1:]) for i in range(8)]
        families=[mean(gaps[i:i+2]) for i in range(0,8,2)]
        effects[b]=dict(average=mean(gaps),positive_scenes=sum(v>1.e-10 for v in gaps),
                        positive_families=sum(v>1.e-10 for v in families),family= families,
                        min_omit=min(omitted),max_omit=max(omitted))
        if not clean and b!='U':
            effects[b]['sampling_se']=math.sqrt(sum(x['var_'+b] for x in sc))/len(sc)
    return dict(scenes=sc,total=total,means=rates,effects=effects)

def compare(data):
    results=aggregate(data)
    e=results['effects']
    ok=(min(q['average'] for q in e.values())>1.e-10 and e['H']['min_omit']>1.e-10
        and e['U']['positive_scenes']>=3 and e['U']['positive_families']>=2)
    return dict(primary=results,cut_as_zero=aggregate(data,True),advance=ok)

if __name__=='__main__':
    folder=Path(__file__).parent/'recorded'
    out=compare(json.loads((folder/'summary.json').read_text()))
    (folder/'comparison.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(out['primary']['total'],out['primary']['means'],out['advance'])
