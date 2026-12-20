"""Aggregate the terminal action differences without exporting traces or instance IDs."""
from pathlib import Path
import json

def summarize(folder):
    root=Path(folder)
    def read(file):return json.loads(file.read_text())
    def items(name):return read(root/'output'/('100-'+name+'.json'))['items']
    diffs=[]
    for pos,(a,b) in enumerate(zip(items('memory'),items('joint'),strict=True),1):
        if a['actions']==b['actions'] and b['flips']==0:
            continue
        def brief(v):
            return dict(decisions=len(v['actions']),unique_tools=len(set(v['actions'])-{0}),
                stopped=v['terminated'],flips=v['flips'],correct=v['correct'],applicable=v['total'])
        diffs.append(dict(position=pos,memory=brief(a),joint=brief(b),changed=a['actions']!=b['actions']))
    training={}
    for arm in ('base','memory','joint'):
        r=[read(p)['score'] for p in (root/'record').glob('train-'+arm+'-*.json')]
        assert len(r)==28 and not any(x.get('infrastructure_errors') for x in r)
        training[arm]=sum(all(x['correct'] for x in s['atom_scores'] if x['applicable']) for s in r)
    return dict(terminal=diffs,acquisition_full=training)

if __name__=='__main__':
    import sys
    print(json.dumps(summarize(sys.argv[1])))
