"""Analyze matched episodes without treating random directions as new tasks."""
from collections import Counter
from statistics import mean
from random import Random
from pathlib import Path
import json

R=['R1','R2','R3','R4','R5']
KEYS=['A','D']+R

def analyze(s):
    data=s['data']
    assert len(data)==45 and {(z['k'],z['j']) for z in data}=={(k,j) for k in range(9) for j in range(5)}
    inds=[[i for i,z in enumerate(data) if z['k']==k] for k in range(9)]
    success={}
    score={}
    for name in KEYS:
        a=[row['scores'][name] for row in data]
        good=[int(x['correct']==x['total']) for x in a]
        success[name]=good
        energy=[sum(v[k] for x in a for v in x['energy']) for k in range(3)]
        by_layer=[sum(x['energy'][i][1] for x in a) for i in range(3)]
        score[name]=dict(n=sum(good),fsr=100*mean(good),by_family=[sum(good[i] for i in ii) for ii in inds],
                     amr=100*mean(x['correct']/x['total'] for x in a),
                     pooled=100*sum(x['correct'] for x in a)/sum(x['total'] for x in a),
                     calls=sum(x['calls'] for x in a),stop=dict(Counter(x['stop'] for x in a)),
                     points=sum(x['points'] for x in a),multi=sum(x['points']>1 for x in a),
                     coverage=sum(x['points']>0 for x in a),writes=sum(x['writes'] for x in a),
                     energy=energy,by_layer=by_layer,
                     changed_text=sum(x['first_change'] is not None for x in a),
                     changed_tool_order=sum(not x['same_tool_order_A'] for x in a),
                     changed_only_arguments=sum(x['same_tool_order_A'] and not x['same_A'] for x in a),
                     changed_calls=sum(not x['same_A'] for x in a),changed_vs_D=sum(not x['same_D'] for x in a))
    success['random']=[sum(t)/5 for t in zip(*(success[k] for k in R))]
    score['random']=dict(n=sum(success['random']),fsr=mean(score[k]['fsr'] for k in R),
                amr=mean(score[k]['amr'] for k in R),pooled=mean(score[k]['pooled'] for k in R),
                by_family=[sum(success['random'][i] for i in ii) for ii in inds])
    rng=Random(308)
    resamples=[rng.choices(range(9),k=9) for _ in range(10000)]
    def contrast(a,b):
        d=[x-y for x,y in zip(success[a],success[b])]
        effects=[100*mean(d[i] for i in ii) for ii in inds]
        sampled=sorted(sum(effects[i] for i in f)/9 for f in resamples)
        loo=[(sum(effects)-z)/8 for z in effects]
        return dict(pp=100*mean(d),by_family=effects,lower=sampled[249],upper=sampled[9749],
                    loo=loo,win=sum(x>0 for x in d),loss=sum(x<0 for x in d),
                    improved=sum(x>0 for x in effects),hurt=sum(x<0 for x in effects))
    contrasts={'D-'+b:contrast('D',b) for b in ['A','random']+R}
    contrasts.update({b+'-A':contrast(b,'A') for b in R+['random']})
    stable=all(contrasts['D-'+k]['lower']>0 and min(contrasts['D-'+k]['loo'])>0 for k in ['A','random'])
    stable=stable and all(contrasts['D-'+r]['pp']>0 for r in R)
    moves=[]
    for i,case in enumerate(data):
        if any(success[k][i]!=success['A'][i] for k in KEYS):
            moves.append(dict(k=case['k'],j=case['j'],correct=[k for k in KEYS if success[k][i]]))
    return dict(arms=score,pairs=contrasts,stable=stable,moves=moves)

if __name__=='__main__':
    p=Path(__file__).parent/'recorded'
    v=analyze(json.loads((p/'summary.json').read_text()))
    (p/'comparison.json').write_text(json.dumps(v,indent=2)+'\n')
    for name,b in v['arms'].items():
        print(name,b['n'],round(b['fsr'],2),round(b['amr'],2),b['by_family'])
    print('stable',v['stable'])
