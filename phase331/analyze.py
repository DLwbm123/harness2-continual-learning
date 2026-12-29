"""Rebuild the gate and development analysis from anonymized paired decisions."""
from collections import Counter
import json
from pathlib import Path
from progress import summarize,compare

def verify(r):
    pairs=r['pairs']
    assert len(r['train_groups'])==9 and len(r['gather'])==18
    assert all(p['idx']==i for i,p in enumerate(pairs))
    assert len(set((p['q'],p['rep'],p['stage']) for p in pairs))==len(pairs)
    s,_=summarize(pairs,r['train_groups'])
    assert s==r['support']
    print(s)
    for j in range(3):
        a=[p for p in pairs if p['stage']==j]
        print('stage',j,len(a),dict(Counter(p['choice'] for p in a)))
    print('paths by progress',Counter(tuple(x['level']) for x in r['gather']))
    print('failed decodes',sum(x['invalid'] for x in r['gather']),
          'censored continuations',sum(sum(x['cutoff']) for x in pairs))
    print('single comparisons',Counter((a>b)-(b>a) for p in pairs for a,b in p['ends']))
    print('distinct parents by winning direction', {k:len({p['q'] for p in pairs if p['choice']==k})
                                                   for k in ('student','teacher')})
    if s['advance']:
        assert compare(r['dev'])==r['review']
        for k,v in r['updates'].items():
            print(k,v['updates'],v['mean_kl'],v['relative_margin_after'])
        print(r['review'])
    else:assert 'dev' not in r and 'updates' not in r

if __name__=='__main__':verify(json.loads(Path('recorded/summary.json').read_text()))
