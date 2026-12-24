"""Training-only check of instruction forms and legal verbs using the public simulator API."""
from collections import Counter
import json,re
from world import batch,envs

FUNCTION=set('a an some in on into at with the under first then find place take two put and it them this clean hot cool heat wash rinse chill look examine to move use'.split())

def inspect():
    groups=json.load(open('cohort.json'))
    scan=[]
    for i,part in enumerate(groups):
        forms,verbs=Counter(),Counter()
        for n,p in enumerate(part['fit']):
            text,menu=batch({'op':'start','ids':[p],'audit':False})[0]
            words=re.findall(r'[a-z0-9]+',text.rsplit('Your task is to:',1)[-1].strip().lower())
            forms[' '.join(w if w in FUNCTION else '*' for w in words)]+=1
            if n>=3:continue
            seen=set()
            for j in range(45):
                grab=next((a for a in menu if a.startswith('take ')),None)
                a=grab or next((a for v in ('open ','go to ') for a in menu if a.startswith(v) and a not in seen),None)
                if not a:break
                seen.add(a)
                obs=batch({'op':'step','actions':[a]})[0][0]
                if not obs:break
                _,menu=obs
                if grab:
                    verbs.update({w.partition(' ')[0] for w in menu})
                    break
        z=dict(family=i,fit=len(part['fit']),templates=dict(forms),after_pick=dict(sorted(verbs.items())))
        scan.append(z)
        print(json.dumps(z),flush=True)
    for e in envs:e.close()
    return scan

if __name__=='__main__':inspect()
