"""Post hoc observation audit of aligned training records only.
Looks ahead ONLY to label a recorded transition, never for action selection or fitting.
No replay, simulator, native outcomes, or evaluation records."""
from collections import Counter,defaultdict
from pathlib import Path
import ast
import json
import re

def parse(row,tok):
    prompt=tok.decode(row['ids'][:row['start']],skip_special_tokens=False)
    act=tok.decode(row['ids'][row['start']+row['first']:],skip_special_tokens=False).strip()
    text=prompt.split('Your ultimate goal is:',1)[1].split('### CURRENT STATE ###',1)[0].lower()
    hint=re.search(r'Your initial proposal, "(.*?)", has already been tried',prompt)
    menu=ast.literal_eval(prompt.rsplit('Admissible actions: ',1)[1].split('\n\n',1)[0].strip())
    assert act in menu and (not hint or hint[1] in menu and hint[1]!=act)
    return dict(t=row['t'],i=row['i'],menu=tuple(menu),act=act,gain=row['gain'],
                words=set(re.findall('[a-z0-9]+',text)),hint=hint[1] if hint else None)

def novelty(menu,seen,goal):
    diff=set(menu)-seen
    # Measure inspectable changes only. Do not reward toggling open/closed or walking back.
    interactions=[a.lower().split() for a in diff
                  if a.split()[0] in ('open','take','clean','heat','cool','use','put','move')]
    return dict(new_interaction=bool(interactions),
                new_pick=any(x[0]=='take' for x in interactions),
                goal_word=any(len(x)>1 and x[1] in goal for x in interactions),
                goal_pick=any(len(x)>1 and x[0]=='take' and x[1] in goal for x in interactions))

def record(buckets,k,features):
    buckets[k].update(n=1)
    buckets[k].update(features)

def inspect(directory,slot,tok):
    counts=defaultdict(Counter)
    for stage in range(6):
        key=f'{slot if stage else "5"}.{stage}'
        data=json.loads((directory/(key+'.sample')).read_text())
        prompts=json.loads((directory/(key+'.rows')).read_text())
        paths=defaultdict(dict)
        matches=defaultdict(list)
        for e in data.get('events',[]):
            if e['changed'] and e['used']:
                matches[e['scene'],e['turn']].append(e)
        assert data['stats']['unaligned']==0 and len(prompts)==data['stats']['eligible']
        for z in prompts:
            paths[z['i']][z['t']]=parse(z,tok)
        for i in sorted(paths):
            path=paths[i]
            seen=set()
            prior={}
            for t,row in sorted(path.items()):
                if t-1 not in path:
                    seen.clear()
                    prior.clear()
                menu=row['menu']
                seen.update(menu)
                key=menu,row['act']
                next_row=path.get(t+1)
                event=None
                if row['hint']:
                    event=matches[i//4,t].pop(0)
                    assert (menu,row['hint']) in prior
                    record(counts,'changes',dict(observed=next_row is not None))
                if next_row:
                    after=next_row['menu']
                    f=novelty(after,seen,row['words'])
                    if key in prior:
                        record(counts,'repeated',dict(identical_next=after==prior[key],**f))
                    if event:
                        tag='better' if event['delta']>1e-9 else 'worse' if event['delta']<-1e-9 else 'equal'
                        record(counts,'changed_'+tag,dict(same_next_as_prior=after==prior[menu,row['hint']],
                                                         cut=event['censored'],**f))
                    if t<=12 and row['gain']==0:
                        later=[]
                        for k in range(1,4):
                            if t+k not in path:break
                            later.append(path[t+k]['gain'])
                        result=dict(progress=any(later),unresolved=len(later)<3 and not any(later))
                        record(counts,'zero_step',dict(**result,**f))
                        for name,value in f.items():
                            record(counts,name+'_'+str(int(value)),result)
                        if row['act'].startswith('go to '):
                            record(counts,'navigation_'+str(int(f['new_interaction'])),result)
                    prior[key]=after
                if row['gain']>0:prior.clear()
        assert not any(matches.values())
    return counts

if __name__=='__main__':
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file('model/tokenizer.json')
    assert all(Path(f'output/{s}.trained').exists() for s in '57')
    past=Path('../trial315/output')
    result={k:inspect(p,s,tok) for k,p,s in [
        ('U',past,'5'),('C',past,'7'),('F',Path('output'),'5'),('H',Path('output'),'7')]}
    print(json.dumps(result,allow_nan=False,separators=(',',':')))
