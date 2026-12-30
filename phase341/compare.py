import json
from pathlib import Path
def check(root):
    def load(i):return json.loads((root/f'phase{i}/recorded/summary.json').read_text())
    z=load(340)
    rows={(x['idx'],x['cue'],x['net'],x['rep']):x for x in z['rows']}
    assert len(rows)==1920
    def compare(a,b,key):
        pairs=[(rows[i,c,k,s][key],rows[i,c,k2,s2][key]) for (k,s),(k2,s2) in zip(a,b,strict=True) for i in range(80) for c in 'NTCG']
        return dict(n=len(pairs),agree=sum(x==y for x,y in pairs),first=sum(x for x,y in pairs),second=sum(y for x,y in pairs))
    cases={
        'menu':([('base',0)],[('r3',0)],'menu'),
        'greedy':([('base',0)],[('r3',0)],'toward'),
        'sampled':([('base',1),('base',2)],[('r3',1),('r3',2)],'toward'),
        **{k+'_rng':([(k,1)],[(k,2)],'toward') for k in ('base','r3')}}
    counts={k:compare(*v) for k,v in cases.items()}
    h=load(339)
    rates={str(i):v[key][1]/v['resources']['seconds'] for i,v,key in [(339,h,'decoded'),(340,z,'natural_cost')]}
    return dict(agreement=counts,natural_tokens_per_wall_second=rates)
if __name__=='__main__':print(json.dumps(check(Path('..')),indent=2))
