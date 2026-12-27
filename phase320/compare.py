"""Scene-equal comparisons, signed gains and sensitivity to omitted scenes."""
from pathlib import Path
import json
from statistics import mean

CODES=('U','K','J','F','L','R','random','O')
def rate(s,code,key='total'):
    def point(a):return s['options'][a][key]/s['n']
    if code=='random':
        q=s['options']['R']['switched']/s['n']
        if key=='switched':return q
        return (1.-q)*point('U')+q*point('K')
    return point(code)

def comparison(cells,a,b):
    y=[rate(s,a)-rate(s,b) for s in cells]
    def nums(z):return [round(v,8) for v in z]
    group=[mean(y[t:t+2]) for t in range(0,len(y),2)]
    omit=[mean(y[:t]+y[t+1:]) for t in range(len(y))] if len(y)>1 else []
    return dict(mean=round(mean(y),8),family=nums(group),per_scene=nums(y),
                plus=sum(v>1.e-10 for v in y),minus=sum(v< -1.e-10 for v in y),
                min_omit=round(min(omit),8) if omit else None,
                max_omit=round(max(omit),8) if omit else None)

def report(scenes):
    stats=dict(n=sum(s['n'] for s in scenes),cut=sum(s['cut'] for s in scenes),
               n_scenes=len(scenes),vote_diff=sum(s['judge_split'] for s in scenes))
    table={}
    for a in CODES:
        t=dict(discounted=round(mean(rate(s,a) for s in scenes),8),
               any_pct=round(100*mean(rate(s,a,'any_gain') for s in scenes),5))
        if a!='random':
            t.update({k:sum(s['options'][a][k] for s in scenes) for k in ['switched','plus','minus']})
            for k in ['positive','negative']:
                t[k]=round(mean(rate(s,a,k) for s in scenes),8)
            t['tie']=stats['n']-t['plus']-t['minus']
        else:t['switched']=table['R']['switched']
        table[a]=t
    stats['table']=table
    stats['effects']={a+'-'+b:comparison(scenes,a,b) for a,b in
                      [('R','U'),('R','K'),('R','J'),('R','random'),('R','L'),
                       ('K','U'),('J','U'),('L','U'),('O','U')]}
    stats['vs_frozen']=comparison(scenes[2:],'R','F') if len(scenes)>2 else None
    stats['changes']={k:sum(s['changed'][k] for s in scenes) for k in 'JLF'}
    stats['veto']=sum(s['risk_veto'] for s in scenes)
    return stats

def compare(data):
    scenes=data['scenes']
    assert len(scenes)==2*data['stages'] and len(scenes)>=4
    assert all(s['stage']==i//2+1 for i,s in enumerate(scenes))
    main=report(scenes[2:])
    res={'initial':report(scenes[:2]),'main':main}
    if len(scenes)==10:
        effects=main['effects']
        res['advance']=(0<main['table']['R']['switched']<main['n']
                        and all(effects['R-'+a]['mean']>0 for a in ['U','K','J','random'])
                        and main['vs_frozen']['mean']>0 and effects['R-U']['min_omit']>0)
    else:res['advance']=None
    return res

if __name__=='__main__':
    root=Path(__file__).parent/'recorded'
    result=compare(json.loads((root/'summary.json').read_text()))
    (root/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['main']['table'],indent=2))
    print('advance',result['advance'])
