"""Matched-prefix stability of the first independently sampled trajectories.
No benchmark labels or retuning. Compare agreement before the auxiliary update can have any effect.
"""
from pathlib import Path
from collections import Counter
from itertools import combinations
from tokenizers import Tokenizer
import json
from common import OUT,load
from observations import parse

def pack(a,tok):
    data=load(OUT/f'{a}.1.rows')
    assert load(OUT/f'{a}.1.sample')['stats']['unaligned']==0
    ids={}
    for r in data:
        prefix=r['ids'][:r['start']]
        response=r['ids'][r['start']:]
        ids[r['i'],r['t']]=(prefix,response,parse(r,tok)['act'])
    return ids

def assess(x,y):
    stats=Counter()
    starts=[]
    for i in range(8):
        first=None
        for t in range(16):
            a,b=x.get((i,t)),y.get((i,t))
            if a is None or b is None:
                stats['joint_missing' if a is b else 'one_missing']+=1
                first=['end_or_unavailable',t]
                break
            if a[0]!=b[0]:
                first=['prompt',t]
                stats['prompt_mismatch']+=1
                break
            stats['matched_prompt']+=1
            if a[1]!=b[1]:stats['different_tokens']+=1
            if a[2]!=b[2]:
                stats['different_action']+=1
                first=['action',t]
                break
            stats['matched_action']+=1
        starts.append(first or ['all',16])
    stats['identical_prompt_at_zero']=sum((i,0) in x and (i,0) in y and x[i,0][0]==y[i,0][0] for i in range(8))
    return dict(stats=stats,first_break=starts)

def diagnostic(arms):
    tok=Tokenizer.from_file('model/tokenizer.json')
    values={i:pack(i,tok) for i in arms}
    return {a+'_'+b:assess(values[a],values[b]) for a,b in combinations(arms,2)}

if __name__=='__main__':print(json.dumps(diagnostic('0123'),separators=(',',':')))
