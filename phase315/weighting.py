"""Assign per-token weights with an explicit uniform control. No environment calls."""
import math
from common import span

def menu_index(tokenizer,commands):
    # Python's integers serve as unbounded membership bit sets.
    result={}
    for i,cmd in enumerate(commands):
        for prefix in ('',' '):
            for v in tokenizer.encode(prefix+cmd,add_special_tokens=False):
                result[v]=result.get(v,0)|(1<<i)
    return result

def competition(token_id,options,index,selected,all_bits):
    chosen=index.get(token_id,0)
    if not chosen&selected or chosen==all_bits:return 0.
    # vLLM returns the chosen token too, even when its rank exceeds eight.
    # Only genuine top-eight alternatives with disjoint action supports count.
    values=[]
    for v,p in options.items():
        if v==token_id or p.rank is None or p.rank>8:continue
        other=index.get(v,0)
        if other and not other&chosen:values.append(math.exp(float(p.logprob)))
    score=math.fsum(values)
    assert math.isfinite(score) and 0<=score<=1.00001
    return min(1.,score)

def capture(tokenizer,prompt,reply,cmd,commands):
    z=span(tokenizer,prompt,reply,cmd)
    if z is None:return None
    n=len(z['ids'])-len(prompt)
    assert 0<n<=640 and n<=len(reply.token_ids)
    index=menu_index(tokenizer,commands)
    selected=1<<commands.index(cmd)
    all_bits=(1<<len(commands))-1
    ids=list(reply.token_ids[:n])
    options=reply.logprobs[:n]
    raw=[float(d[v].logprob) for v,d in zip(ids,options,strict=True)]
    assert all(math.isfinite(x) for x in raw)
    weights=[competition(v,d,index,selected,all_bits) for v,d in zip(ids,options,strict=True)]
    first=z['start']-len(prompt)
    assert raw[first:]==z['raw'] and z['ids'][len(prompt):]==ids
    z.update(first=first,start=len(prompt),raw=raw,competition=weights)
    return z

def weights(row,focused):
    n=len(row['raw'])
    mass=row['competition']
    assert n>0 and len(mass)==n
    if not focused:return [1./n]*n
    denom=1.+math.fsum(mass)
    result=[(1./n+c)/denom for c in mass]
    assert min(result)>0 and math.isclose(math.fsum(result),1.,abs_tol=1e-10)
    return result

def diagnostics(rows):
    active=[r for r in rows if abs(r['adv'])>1e-7]
    early=late=moved=0.
    count=positions=0
    for r in active:
        c=r['competition']
        total=math.fsum(c)
        i=r['first']
        early+=math.fsum(c[:i])/(1.+total)
        late+=math.fsum(c[i:])/(1.+total)
        positions+=sum(x>0 for x in c)
        change=math.fsum(abs(x-1./len(c)) for x in weights(r,True))*.5
        moved+=change
        count+=int(change>1.e-7)
    return dict(active_tokens=sum(len(x['raw']) for x in active),
                reweighted=count,candidate_positions=positions,pre_extra=early,command_extra=late,
                total_variation=moved,pre_nll=-sum(sum(q['raw'][:q['first']]) for q in active),
                command_nll=-sum(sum(q['raw'][q['first']:]) for q in active),
                command_active_tokens=sum(len(x['raw'])-x['first'] for x in active))
