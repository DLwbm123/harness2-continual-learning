"""Offline check of paired trajectories, eligibility and the pre-specified training screen.
Run with Python 3.10+ and only the standard library from the published folder.
"""
from pathlib import Path
import json
import sys

def check(path):
    z=json.loads(Path(path).read_text())
    base=Path(__file__).resolve().parent
    sys.path.insert(0,str(base.parent/'phase328'))
    sys.path.insert(0,str(base))
    # Only public helper definitions are needed. Nothing is loaded from training directories.
    import pairing
    import measure
    d=z['decision']
    for row in d['comparisons']:
        result=pairing.judge(row['probes'])
        assert all(row[k]==v for k,v in result.items())
    kept=[v for v in d['comparisons'] if v['keep']]
    assert d['retained']==len(kept) and pairing.enough(kept)==d['ready']
    assert d['alternative']==len(d['comparisons'])
    print('Decisions',d['states'],'contrasts',d['alternative'],'kept',len(kept))
    if z['stage']!='completed':
        print(z['stage'])
        return
    ids={v['idx'] for v in z['encoding']['stats']}
    assert ids<={v['idx'] for v in kept}
    out=measure.summarize(z['checks'],z['rollouts'])
    assert all(z[k]==v for k,v in out.items())
    for net in pairing.ARMS:
        v=out['results'][net]['all']
        print(net,'clean',v['clean'],'strict',v['strict'],'n',v['n'])
    print('Screen',out['gate'])

if __name__=='__main__':
    check(Path(__file__).resolve().parent/'recorded/summary.json')
