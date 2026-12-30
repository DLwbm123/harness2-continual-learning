"""Post-hoc equivalence audit. Never load this file while learning or selecting."""
from pathlib import Path
from collections import Counter
import re,json

def collect():
    from core import credit
    from io328 import read,out
    assert Path('guard.exit').read_text().strip()=='0'
    assert Path('sealed').exists() and Path('evaluated').exists()
    scores=read(out('score'))
    d={}
    for k,episodes in read(out('eval')).items():
        d[k]=[]
        for e in episodes:
            goal=e['obs'][0].rsplit('Your task is to:',1)[1].strip()
            s=dict(words=set(re.findall('[a-z0-9]+',goal.lower())),value=0.,held=None,taken=set(),
                   changed=set(),placed=set(),evidence=[])
            for a in e['acts']:credit(s,a)
            f='ABCDE'[e['f']]
            q=e['q']
            d[k].append(dict(f=f,q=q,y=scores[k][f][q],v=int(s['value']==1.),fallback=e['fallback']))
    return d

if __name__=='__main__':
    if Path('recorded/proxy.json').exists():d=json.loads(Path('recorded/proxy.json').read_text())
    else:d=collect()
    rows=[x for k in 'NKURPCJ' for x in d[k]]
    assert len(rows)==140
    for subset in (rows,[x for x in rows if x['fallback']==0]):
        print('n',len(subset),'(proxy, outcome)',Counter((x['v'],x['y']) for x in subset))
