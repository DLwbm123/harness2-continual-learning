"""Include the two actual entry decisions directly preceding an old-target intervention."""
from collections import Counter

def extend(paths,measure):
    out=[]
    for old in paths:
        x=old['source']
        if not x['source']:continue
        assert x['source']==x['stage']and x['stage']in(1,3)
        i=len(out);prefix=x['prefix']
        assert len(prefix)>=2
        observations=prefix[:-2]
        last=prefix[-2:];full=last+old['route']
        hist=[t['act']for t in prefix]
        assert all(t['valid']and t['act']in t['menu']for t in observations+full)
        assert last[1]['act']not in last[0]['menu']and last[1]['act']in last[0]['after']
        assert measure(x['goal'],hist)>measure(x['goal'],hist[:-1])
        assert measure(x['goal'],hist+[t['act']for t in old['route']])>x['stage']
        assert len(observations)+len(full)<=16
        key=dict(idx=i,goal=x['goal'],q=x['q'],prefix=observations,menu=last[0]['menu'],stage=x['stage'])
        out.append(dict(idx=i,source=key,route=full))
    return out

def panel(paths):
    return [dict(idx=p['idx'],q=p['source']['q'],stage=p['source']['stage'],
        start=len(p['source']['prefix']),length=len(p['route']),
        verbs=[x['act'].split()[0]for x in p['route']])for p in paths]
