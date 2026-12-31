"""Compare a local command gradient and its timing controls at fixed historical logits."""
from collections import Counter,defaultdict
import math,json,copy
from statistics import mean
from pathlib import Path
from credits import annotate,spread
def report(data,method='chain'):
    z=defaultdict(dict)
    meta=data['fields'];res={}
    for tag,r,q,b,row in data['episodes']:
        z[tag,r,q][b]=[dict(zip(meta,a,strict=True))for a in row]
    batches={k:[g[b]for b in range(4)]for k,g in z.items()}
    assert len(batches)==108
    for mode in ['off','real','shuffle','flat']:
        groups=annotate(copy.deepcopy(batches),mode,35113,method)
        results={}
        for sub in ('all','I','C','R'):
            cats=defaultdict(Counter)
            counts=Counter()
            for (tag,r,q),traces in groups.items():
                if sub not in ['all',tag]:continue
                scores=[t[0]['terminal']for t in traces]
                mu=mean(scores)
                sd=math.sqrt(mean((s-mu)**2 for s in scores))
                is_active=False
                for trace,score in zip(traces,scores,strict=True):
                    adv=(score-mu)/(sd+4.e-8)if sd>1.e-12 else 0.
                    alt=spread(trace,False)
                    for j,z1 in enumerate(trace):
                        if not z1['aligned']:continue
                        counts['aligned']+=1
                        counts['offset_ok']+=int(z1['length']>0)
                        counts['reply_tokens']+=z1['reply'];counts['command_tokens']+=z1['length']
                        value=z1['aux']
                        # Ratio of actual coefficient on a command token. Total gradient unobserved.
                        signed=adv/z1['reply_total'] + value/(z1['rows']*z1['length']) if z1['length'] else adv/z1['reply_total']
                        count=Counter(n=1,raw=int(z1['credit']>0),alt=int(alt[j]>0),
                                      aux_pos=int(value>1.e-10),aux_neg=int(value< -1.e-10),
                                      net_pos=int(signed>1.e-10),net_neg=int(signed< -1.e-10),active=int(abs(signed)>1.e-10),
                                      newly_for_no_grpo=int(sd==0 and abs(value)>1.e-10))
                        if abs(value)>1.e-10:is_active=True
                        cats['all'].update(count)
                        for k in ('goal_instance','ready','closed','wrong_place','other_go','go','open','regress'):
                            if z1[k]:cats[k].update(count)
                counts['questions']+=1
                counts['active']+=int(is_active);counts['new']+=int(is_active and sd==0)
            results[sub]=dict(counts=dict(counts),signals={k:dict(v)for k,v in cats.items()})
        res[mode]=results
    return res
if __name__=='__main__':
    base=Path(__file__).resolve().parent
    print(json.dumps({k:report(json.loads((base/'active.json').read_text()),k)for k in ('chain','noF','live')},indent=2))
