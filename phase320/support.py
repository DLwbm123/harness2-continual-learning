"""Group already-sealed numeric comparisons. No actions, identifiers or trajectories exported."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import json,math

def collect():
    from selector import paired
    from collect import get,OUT
    assert get('guard.exit')==0
    codes={}
    scenes=[{} for _ in range(10)]
    for j in range(1,6):
        def rows(side):
            def at(k):return get(OUT/f's{j}.{side}.{k}')
            runs=at('complete')
            return [r for i in range(0,runs['n'],8) for r in at(f'{i}.part')['rows']]
        prior=get(OUT/f's{j}.0.prior')
        for p,a,b in zip(prior,rows(0),rows(1),strict=True):
            q=paired(p,a,b)
            signature=tuple(q['x'])
            key=str(codes.setdefault(signature,len(codes)))
            vals=scenes[q['scene']-2].setdefault(key,[0,0,0,0.,0.])
            delta=q['k']-q['u']
            vals[0]+=1
            vals[1]+=int(delta>1.e-10)
            vals[2]+=int(delta< -1.e-10)
            vals[3]+=max(delta,0.)
            vals[4]+=min(delta,0.)
    return scenes

def summarize(scenes,raw):
    assert len(scenes)==len(raw['scenes'])==10
    old=defaultdict(list)
    stats=[]
    for j in range(0,10,2):
        merged=defaultdict(list)
        for num,scene in enumerate(scenes[j:j+2]):
            n=sum(x[0] for x in scene.values())
            ref=raw['scenes'][j+num]
            assert n==ref['n']
            assert abs(sum(x[3]+x[4] for x in scene.values())-
                       (ref['options']['K']['total']-ref['options']['U']['total']))<1.e-8
            for key,v in scene.items():merged[key].append((v,n))
        result={k:0 for k in ('n','known','informative','repeat','aligned','opposed','unseen_positive','groups',
                              'single','conflicting','conflicting_n','state_upper','group_upper')}
        for key,items in merged.items():
            count=sum(x[0] for x,n in items)
            pos=sum(x[1] for x,n in items)
            neg=sum(x[2] for x,n in items)
            result['n']+=count
            result['groups']+=1
            result['single']+=int(count==1)
            if pos and neg:
                result['conflicting']+=1
                result['conflicting_n']+=count
            result['state_upper']+=sum(x[3]/n for x,n in items)/2
            result['group_upper']+=max(0.,sum((x[3]+x[4])/n for x,n in items)/2)
            past=old[key]
            if past:result['known']+=count
            informative=sum(int(q[0]) for q in past)
            if informative>=1:result['informative']+=count
            else:result['unseen_positive']+=pos
            if informative>=2:result['repeat']+=count
            score=mean(q[1] for q in past) if past else 0.
            if abs(score)>1.e-10:
                result['aligned']+=pos if score>0 else neg
                result['opposed']+=neg if score>0 else pos
        assert result['group_upper']<=result['state_upper']+1.e-9
        for key,items in merged.items():
            old[key].extend((v[1]+v[2]>0,(v[3]+v[4])/v[0]) for v,n in items)
        stats.append(result)
    main={k:(mean(s[k] for s in stats[1:]) if k.endswith('_upper') else sum(s[k] for s in stats[1:]))
          for k in stats[0]}
    return dict(per_stage=stats,main=main)

if __name__=='__main__':
    root=Path(__file__).parent/'recorded'
    src=root/'groups.json'
    if not src.exists():print(json.dumps(collect(),allow_nan=False,separators=(',',':')))
    else:
        result=summarize(json.loads(src.read_text()),json.loads((root/'summary.json').read_text()))
        (root/'support.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(result['main'])
