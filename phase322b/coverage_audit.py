"""Actor alignment/coverage. Summarize only lengths and counts, never prompt tokens."""
import json
from pathlib import Path
from collections import Counter

def summarize(root):
    batches=[]
    for file in sorted(root.glob('*.orig')):
        name=file.name
        role,j,side=name[0],int(name[1]),int(name[3])
        x=json.loads(file.read_text())
        s=x['stats']
        assert x['batch']==(j*2+int(role=='B'))*2+side
        assert s['decisions']==s['fallback']+s['unaligned']+len(x['rows'])
        steps=[set() for _ in range(8)]
        for r in x['rows']:
            assert 0<=r['i']<8 and 0<=r['t']<16 and r['t'] not in steps[r['i']]
            steps[r['i']].add(r['t'])
        first=4*(j if role=='A' else j-2)+2*side
        counts=Counter()
        for turns in steps:
            stop=next((t for t in range(16) if t not in turns),16)
            # An absent final row could also mean natural termination. Never impute the reason.
            counts.update(through_13=int(stop>=13),empty=int(stop==0),intact=min(13,stop),
                          resumed=int(len(turns)>stop),after_gap=sum(stop<t<=12 for t in turns))
        assert counts['resumed']<=s['fallback']+s['unaligned']
        batches.append(dict(role=role,family=j,first=first,decisions=s['decisions'],
                            fallback=s['fallback'],unaligned=s['unaligned'],**counts))
    assert len(batches)==20
    return batches
if __name__=='__main__':
    print(json.dumps(summarize(Path('output')),separators=(',',':')))
