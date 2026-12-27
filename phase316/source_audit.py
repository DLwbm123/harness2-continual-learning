"""Descriptive opportunity audit of 315 training rows. Never imports the simulator or evaluator."""
from pathlib import Path
from collections import defaultdict,Counter
from itertools import combinations
import ast
import json
import re

def unpack(row,tok):
    prompt=tok.decode(row['ids'][:row['start']],skip_special_tokens=False)
    cmd=tok.decode(row['ids'][row['start']+row['first']:],skip_special_tokens=False).strip()
    goal=prompt.split('Your ultimate goal is:',1)[1].split('### CURRENT STATE ###',1)[0].strip()
    menu=ast.literal_eval(prompt.rsplit('Admissible actions: ',1)[1].split('\n\n',1)[0].strip())
    assert isinstance(menu,list) and all(isinstance(v,str) for v in menu) and cmd in menu
    words=set(re.findall('[a-z0-9]+',goal.lower()))
    pairs=set()
    candidates=set()
    for item in menu:
        x=item.lower().split()
        if len(x)>=6 and x[0]=='take' and 'from' in x:
            pairs.add((x[1],x[-2]))
        elif len(x)>=3 and (x[:2]==['go','to'] or x[0]=='open'):
            candidates.add(x[-2])
    return dict(index=row['i'],t=row['t'],prompt=prompt,cmd=cmd,menu=tuple(menu),
                goal=words,pairs=pairs,places=candidates,gain=row['gain'])

def summarize(slot,tok):
    memory=Counter()
    stats=Counter()
    counts=[]
    for j in range(6):
        src='5' if j==0 else slot
        sampled=json.loads(Path(f'output/{src}.{j}.sample').read_text())['stats']
        raw=json.loads(Path(f'output/{src}.{j}.rows').read_text())
        assert len(raw)==sampled['eligible']
        group=defaultdict(list)
        for item in raw:
            r=unpack(item,tok)
            group[r['index']//4].append(r)
        assert set(group)=={0,1}
        new=[]
        per=Counter()
        for g,rows in group.items():
            per['scenes']+=1
            per['rows']+=len(rows)
            goal=rows[0]['goal']
            assert all(r['goal']==goal for r in rows)
            seen_pairs=set().union(*(r['pairs'] for r in rows))
            new.append(seen_pairs)
            can_see={obj for obj,place in seen_pairs if obj in goal}
            per['observed_target_scenes']+=bool(can_see)
            by_prefix=defaultdict(list)
            observed=set()
            repeated=Counter()
            stalled=Counter()
            first_visit={}
            history=defaultdict(lambda:defaultdict(Counter))
            last={}
            future={}
            for a in reversed(rows):
                i=a['index']
                key=(i,a['t'])
                future[key]=a['gain']+.9*future.get((i,a['t']+1),0.)
                a['q']=future[key]
            for a in rows:
                i=a['index']
                key=(i,a['menu'],a['cmd'])
                if last.get(i,-1)+1!=a['t']:history[i].clear()
                last[i]=a['t']
                if key in observed:
                    per['repeated']+=1
                    per['repeated_gain']+=a['gain']>0
                    per['repeated_later_gain']+=a['q']>0
                    repeated[i]+=1
                tried=history[i][a['menu']]
                if tried and len(tried)<len(a['menu']) and i not in first_visit and a['t']<=12:
                    first_visit[i]=a['t']
                    per['first_return']+=1
                    per['first_return_repeat']+=a['cmd'] in tried
                    per['first_return_direct']+=a['gain']>0
                    per['first_return_next_four']+=any(
                        b['index']==i and a['t']<=b['t']<a['t']+4 and b['gain']>0
                        and all((i,h) in future for h in range(a['t'],b['t']+1)) for b in rows)
                if tried[a['cmd']] and len(tried)<len(a['menu']):
                    per['repeat_without_gain']+=1
                    per['repeat_without_gain_then_gain']+=a['q']>0
                    if not stalled[i]:
                        per['first_repeat_then_gain']+=a['q']>0
                        per['first_repeat_before_last_four']+=a['t']<=12
                        per['first_repeat_immediate']+=last.get((i,'menu'))==a['menu']
                    per['repeated_twice_before']+=tried[a['cmd']]>=2
                    stalled[i]+=1
                last[i,'menu']=a['menu']
                tried[a['cmd']]+=1
                if a['gain']>0:history[i].clear()
                observed.add(key)
                by_prefix[a['prompt']].append(a)
            per['paths_with_repeat']+=len(repeated)
            per['paths_stalled']+=len(stalled)
            for siblings in by_prefix.values():
                if len(siblings)<2:continue
                per['matched_prefixes']+=1
                # Collapse identical commands. A different future alone is insufficient.
                if len({a['cmd'] for a in siblings})<2:continue
                per['different_command']+=1
                if any(a['cmd']!=b['cmd'] and abs(a['q']-b['q'])>1.e-5 for a,b in combinations(siblings,2)):
                    per['different_future']+=1
            if j==0:continue
            per['later_scenes']+=1
            for count in [1,2]:
                match={(obj,loc) for (obj,loc),n in memory.items() if obj in goal and n>=count}
                per[f'prior_word_{count}']+=bool(match)
                per[f'same_pair_{count}']+=bool(match & seen_pairs)
                available=[r for r in rows if any(loc in r['places'] for _,loc in match)]
                per[f'prior_location_{count}']+=bool(available)
                per[f'prior_location_rows_{count}']+=len(available)
        for distinct in new:memory.update(distinct)
        per['decision_count']=sampled['decisions']
        per['excluded']=sampled['fallback']+sampled['unaligned']
        assert per['decision_count']==per['rows']+per['excluded']
        counts.append(dict(per))
        stats.update(per)
    return dict(stats=dict(stats),per_stage=counts)

def gather():
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file('model/tokenizer.json')
    return {label:summarize(s,tok) for s,label in [('5','U'),('7','C')]}

if __name__=='__main__':print(json.dumps(gather(),separators=(',',':')))
