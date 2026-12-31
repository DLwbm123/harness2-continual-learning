from credits import annotate
from collections import defaultdict,Counter
from statistics import mean
import math
def byquestion(raw):
    z=defaultdict(dict)
    for a,r,q,b,trace in raw['episodes']:
        z[a,r,q][b]=[dict(zip(raw['fields'],v,strict=True))for v in trace]
    groups={k:[g[r]for r in range(4)]for k,g in z.items()}
    t=annotate(groups,'real',35113,'live')
    agg=defaultdict(lambda:defaultdict(Counter))
    for (a,r,q),g in t.items():
        values=[ep[0]['terminal']for ep in g]
        mu=mean(values);sd=math.sqrt(mean((v-mu)**2 for v in values))
        for tr,v in zip(g,values,strict=True):
            a0=(v-mu)/(sd+4e-8)if sd else 0.
            for b in tr:
                if not b['aligned']:continue
                w=a0/b['reply_total']+b['aux']/(b['rows']*b['length'])
                for key in ('goal_instance','wrong_place','closed','other_go'):
                    if b[key]:
                        stats=agg[key][q]
                        stats['n']+=1;stats['before']+=int(a0>1e-10);stats['after']+=int(w>1e-10)
    return {k:dict(v)for k,v in agg.items()}