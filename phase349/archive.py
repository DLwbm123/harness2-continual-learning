"""Retain previously feasible two-step actions. Every record comes from a training rollout."""
from io328 import *
from collections import Counter
import random

def suffix(tok,row,cmd):
    # Keep only a token-exact command suffix, with the preceding rationale as fixed context.
    text=tok.decode(row['y'],skip_special_tokens=False)
    if not text.endswith(cmd) or 'Action:' not in text:return None
    for lead in (' ','','\n'):
        tokcmd=tok.encode(lead+cmd,add_special_tokens=False).ids
        if not tokcmd or row['y'][-len(tokcmd):]!=tokcmd:continue
        prefix=row['y'][:-len(tokcmd)]
        if not prefix or not tok.decode(prefix,skip_special_tokens=False).rstrip().endswith('Action:'):continue
        assert row['p'] and len(row['p'])+len(row['y'])<20480
        return dict(p=row['p']+prefix,initial=len(row['p']),y=tokcmd)
    return None

def collect(tok):
    # x1 stores a second optional prompt for a separate method. In 328 the generator
    # asserted that the plain prompt p was actually used. Discard m completely.
    seen=set()
    pairs=[];rejected=Counter()
    for f in range(4):
        data=read(Path('../trial328')/out('x'+str(f)))
        assert len(data)==16 and all(v['f']==f for v in data)
        for ep in data:
            if ep['unaligned']:continue
            steps=ep['steps']
            assert sum(a['valid'] for a in steps)==len(ep['rows'])
            for i,s in enumerate(steps):
                if not s['valid']:break
                if i==0 or s['gain']<=0:continue
                before=steps[i-1]
                if s['act'] in before['menu']:continue
                assert before['after']==s['menu'] and s['act'] in s['menu']
                key=(f,ep['q'],tuple(x['act'] for x in steps[:i+1]))
                if key in seen:continue
                pair=[suffix(tok,ep['rows'][j],steps[j]['act']) for j in (i-1,i)]
                if not all(pair):
                    rejected[f]+=1
                    continue
                seen.add(key)
                pairs.append(dict(f=f,q=ep['q'],rows=pair))
    return pairs,dict(rejected)

def partition(candidates):
    by={}
    for i,x in enumerate(candidates):by.setdefault((x['f'],x['q']),[]).append(i)
    rng=random.Random(34912)
    probe=[];fit=[]
    for k in sorted(by):
        ix=list(by[k])
        rng.shuffle(ix)
        if len(ix)<=1:fit+=ix;continue
        probe.append(ix[0]);fit.extend(ix[1:])
    # A state in the probe is never used in the new regulariser, including with a different suffix.
    exclude={tuple(row['p'][:row['initial']]) for i in probe for row in candidates[i]['rows']}
    fit=[i for i in fit if not any(tuple(row['p'][:row['initial']]) in exclude for row in candidates[i]['rows'])]
    assert not set(fit).intersection(probe)
    def summary(ix):
        return dict(pairs=len(ix),families=[sum(candidates[j]['f']==f for j in ix)for f in range(4)],
                    parents=len({(candidates[j]['f'],candidates[j]['q'])for j in ix}))
    return dict(fit=fit,probe=probe),dict(all=summary(list(range(len(candidates)))),fit=summary(fit),probe=summary(probe))

def batches(data,n):
    rng=random.Random(34917)
    pairs=data['pairs'];by={}
    for i in data['fit']:
        x=pairs[i]
        by.setdefault((x['f'],x['q']),[]).append(i)
    queue={k:[] for k in by}
    parents=[]
    for t in range(n):
        batch=[]
        for i in range(2):
            if not parents:parents=sorted(by);rng.shuffle(parents)
            k=parents.pop()
            if not queue[k]:queue[k]=list(by[k]);rng.shuffle(queue[k])
            batch.append(queue[k].pop())
        yield batch

if __name__=='__main__':
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file('model/tokenizer.json')
    pairs,bad=collect(tok)
    parts,coverage=partition(pairs)
    assert coverage['fit']['pairs']>=16 and coverage['probe']['pairs']>=6
    assert coverage['fit']['families'][0]>=6
    save(out('bank'),dict(pairs=pairs,**parts))
    save(out('coverage'),dict(**coverage,unaligned=bad))
    log('prior coverage',coverage,bad)
